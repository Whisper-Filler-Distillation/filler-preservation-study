"""Local-first experiment records with optional MLflow mirroring."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import secrets
import socket
import subprocess
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

SCHEMA_VERSION = 1
FINAL_STATUSES = {"completed", "failed"}
RUN_FAMILIES = {"B0", "B1", "B2", "B3", "R1", "R2", "R3", "R4", "R5"}
FAILURE_CATEGORIES = {
    "infrastructure",
    "data",
    "training",
    "evaluation",
    "cancelled",
}
LEDGER_FIELDS = [
    "run_id",
    "run_family",
    "status",
    "created_at",
    "updated_at",
    "config_path",
    "config_sha256",
    "seed",
    "git_commit",
    "git_dirty",
    "mlflow_run_id",
    "metrics_json",
    "failure_category",
]


class TrackingError(RuntimeError):
    """Raised when an experiment record violates the tracking contract."""


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _run_git(project_root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(project_root), *args],
        check=False,
        text=True,
        capture_output=True,
        timeout=15,
    )


def capture_git_state(project_root: Path) -> dict[str, Any]:
    commit_result = _run_git(project_root, "rev-parse", "HEAD")
    if commit_result.returncode != 0:
        return {
            "available": False,
            "commit": None,
            "dirty": None,
            "status_sha256": None,
            "diff_sha256": None,
        }

    status_result = _run_git(project_root, "status", "--porcelain", "--", ".")
    unstaged = _run_git(project_root, "diff", "--binary", "--", ".")
    staged = _run_git(project_root, "diff", "--binary", "--cached", "--", ".")
    status = status_result.stdout
    diff = unstaged.stdout + staged.stdout
    return {
        "available": True,
        "commit": commit_result.stdout.strip(),
        "dirty": bool(status.strip()),
        "status_sha256": sha256_bytes(status.encode("utf-8")),
        "diff_sha256": sha256_bytes(diff.encode("utf-8")),
    }


def capture_hardware() -> dict[str, Any]:
    hardware: dict[str, Any] = {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "processor": platform.processor() or None,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpu": None,
    }
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader",
            ],
            check=False,
            text=True,
            capture_output=True,
            timeout=10,
        )
        if result.returncode == 0:
            hardware["gpu"] = [
                line.strip() for line in result.stdout.splitlines() if line.strip()
            ]
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass
    return hardware


def load_yaml(path: Path) -> dict[str, Any]:
    try:
        value = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise TrackingError(f"Cannot read YAML config {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise TrackingError(f"Config must contain a YAML object: {path}")
    return value


def load_metrics(path: Path) -> dict[str, float]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise TrackingError(f"Cannot read metrics JSON {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise TrackingError("Metrics JSON must contain an object")

    flattened = flatten_mapping(value)
    metrics: dict[str, float] = {}
    for key, metric in flattened.items():
        if isinstance(metric, bool) or not isinstance(metric, (int, float)):
            raise TrackingError(f"Metric {key!r} must be numeric, got {metric!r}")
        metrics[key] = float(metric)
    if not metrics:
        raise TrackingError("Metrics JSON contains no numeric metrics")
    return metrics


def flatten_mapping(
    value: dict[str, Any], prefix: str = "", separator: str = "."
) -> dict[str, Any]:
    flattened: dict[str, Any] = {}
    for key, child in value.items():
        name = f"{prefix}{separator}{key}" if prefix else str(key)
        if isinstance(child, dict):
            flattened.update(flatten_mapping(child, name, separator))
        else:
            flattened[name] = child
    return flattened


def make_run_id(run_family: str) -> str:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return f"{stamp}-{run_family.upper()}-{secrets.token_hex(4)}"


def _path_for_record(path: Path, project_root: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(project_root.resolve()).as_posix()
    except ValueError:
        return str(resolved)


def _atomic_write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def _mlflow_client(project_root: Path) -> tuple[Any, str] | tuple[None, None]:
    try:
        import mlflow
        from mlflow.tracking import MlflowClient
    except ImportError:
        return None, None

    default_db = project_root / "artifacts" / "mlflow" / "mlflow.db"
    default_db.parent.mkdir(parents=True, exist_ok=True)
    tracking_uri = os.environ.get(
        "MLFLOW_TRACKING_URI", f"sqlite:///{default_db.resolve()}"
    )
    mlflow.set_tracking_uri(tracking_uri)
    return MlflowClient(tracking_uri=tracking_uri), tracking_uri


def _ensure_mlflow_experiment(client: Any, project_root: Path) -> str:
    name = "whisper-filler-distill"
    experiment = client.get_experiment_by_name(name)
    if experiment is not None:
        return experiment.experiment_id
    artifact_root = (project_root / "artifacts" / "mlflow" / "artifacts").resolve()
    artifact_root.mkdir(parents=True, exist_ok=True)
    return client.create_experiment(name, artifact_location=artifact_root.as_uri())


def _mirror_start(
    project_root: Path,
    record: dict[str, Any],
    config: dict[str, Any],
) -> tuple[str | None, str | None, str | None]:
    try:
        client, tracking_uri = _mlflow_client(project_root)
        if client is None:
            return None, None, "MLflow is not installed; local record only"
        experiment_id = _ensure_mlflow_experiment(client, project_root)
        run = client.create_run(
            experiment_id,
            tags={
                "mlflow.runName": record["run_id"],
                "run_family": record["run_family"],
                "local_record": record["record_path"],
                "git_commit": record["git"]["commit"] or "unavailable",
                "git_dirty": str(record["git"]["dirty"]),
            },
        )
        parameters = flatten_mapping(config)
        parameters.update(
            {
                "run_id": record["run_id"],
                "command": record["command"],
                "config_sha256": record["config"]["sha256"],
                "seed": record["seed"],
            }
        )
        for key, value in parameters.items():
            if value is None:
                continue
            client.log_param(run.info.run_id, key[:250], str(value)[:500])
        return run.info.run_id, tracking_uri, None
    except Exception as exc:  # MLflow is optional; preserve local evidence.
        return None, None, f"{type(exc).__name__}: {exc}"


def _mirror_end(
    project_root: Path,
    record: dict[str, Any],
    metrics: dict[str, float] | None,
    status: str,
) -> str | None:
    run_id = record.get("mlflow", {}).get("run_id")
    if not run_id:
        return record.get("mlflow", {}).get("error")
    try:
        client, _ = _mlflow_client(project_root)
        if client is None:
            return "MLflow became unavailable before run termination"
        if metrics:
            for key, value in metrics.items():
                client.log_metric(run_id, key[:250], value)
        if record.get("notes"):
            client.set_tag(run_id, "notes", record["notes"][:5000])
        if record.get("failure"):
            client.set_tag(run_id, "failure.category", record["failure"]["category"])
            client.set_tag(run_id, "failure.reason", record["failure"]["reason"][:5000])
        client.set_terminated(
            run_id, status="FINISHED" if status == "completed" else "FAILED"
        )
        return None
    except Exception as exc:  # MLflow failure must not destroy the local record.
        return f"{type(exc).__name__}: {exc}"


@dataclass
class ExperimentStore:
    project_root: Path

    def __post_init__(self) -> None:
        self.project_root = self.project_root.resolve()
        self.experiments_dir = self.project_root / "experiments"
        self.records_dir = self.experiments_dir / "records"
        self.ledger_path = self.experiments_dir / "ledger.csv"
        self.records_dir.mkdir(parents=True, exist_ok=True)

    def record_path(self, run_id: str) -> Path:
        if not run_id or "/" in run_id or "\\" in run_id or ".." in run_id:
            raise TrackingError(f"Invalid run ID: {run_id!r}")
        return self.records_dir / f"{run_id}.json"

    def read(self, run_id: str) -> dict[str, Any]:
        path = self.record_path(run_id)
        if not path.is_file():
            raise TrackingError(f"Unknown run ID: {run_id}")
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise TrackingError(f"Invalid run record {path}: {exc}") from exc
        if not isinstance(value, dict):
            raise TrackingError(f"Run record is not an object: {path}")
        return value

    def list_records(self) -> list[dict[str, Any]]:
        records = []
        for path in sorted(self.records_dir.glob("*.json")):
            try:
                value = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise TrackingError(f"Invalid run record {path}: {exc}") from exc
            if isinstance(value, dict):
                records.append(value)
        return sorted(records, key=lambda item: item["created_at"])

    def start(
        self,
        *,
        run_family: str,
        config_path: Path,
        command: str,
        seed: int | None = None,
        manifests: list[Path] | None = None,
        notes: str | None = None,
        run_id: str | None = None,
    ) -> dict[str, Any]:
        family = run_family.upper()
        if family not in RUN_FAMILIES:
            raise TrackingError(
                f"Unknown run family {run_family!r}; expected "
                + ", ".join(sorted(RUN_FAMILIES))
            )
        config_path = config_path.resolve()
        if not config_path.is_file():
            raise TrackingError(f"Config does not exist: {config_path}")
        if not command.strip():
            raise TrackingError("Command cannot be empty")

        config = load_yaml(config_path)
        configured_family = str(config.get("run_family", family)).upper()
        if configured_family != family:
            raise TrackingError(
                f"Config run_family is {configured_family}, not requested {family}"
            )
        configured_seed = config.get("seed")
        if seed is None and isinstance(configured_seed, int):
            seed = configured_seed

        identifier = run_id or make_run_id(family)
        record_path = self.record_path(identifier)
        if record_path.exists():
            raise TrackingError(f"Run record already exists: {identifier}")

        manifest_records = []
        for manifest in manifests or []:
            manifest = manifest.resolve()
            if not manifest.is_file():
                raise TrackingError(f"Dataset manifest does not exist: {manifest}")
            manifest_records.append(
                {
                    "path": _path_for_record(manifest, self.project_root),
                    "sha256": sha256_file(manifest),
                }
            )

        timestamp = utc_now()
        artifacts_dir = self.project_root / "artifacts" / "runs" / identifier
        artifacts_dir.mkdir(parents=True, exist_ok=False)
        record: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "run_id": identifier,
            "run_family": family,
            "status": "running",
            "created_at": timestamp,
            "updated_at": timestamp,
            "command": command.strip(),
            "seed": seed,
            "config": {
                "path": _path_for_record(config_path, self.project_root),
                "sha256": sha256_file(config_path),
            },
            "datasets": manifest_records,
            "git": capture_git_state(self.project_root),
            "hardware": capture_hardware(),
            "artifacts_dir": _path_for_record(artifacts_dir, self.project_root),
            "record_path": _path_for_record(record_path, self.project_root),
            "metrics": {},
            "notes": notes or "",
            "failure": None,
            "mlflow": {
                "run_id": None,
                "tracking_uri": None,
                "error": None,
            },
        }
        mlflow_run_id, tracking_uri, mlflow_error = _mirror_start(
            self.project_root, record, config
        )
        record["mlflow"] = {
            "run_id": mlflow_run_id,
            "tracking_uri": tracking_uri,
            "error": mlflow_error,
        }
        _atomic_write_json(record_path, record)
        self.rebuild_ledger()
        return record

    def finish(
        self, run_id: str, metrics_path: Path, notes: str | None = None
    ) -> dict[str, Any]:
        record = self.read(run_id)
        self._require_running(record)
        metrics = load_metrics(metrics_path.resolve())
        record["status"] = "completed"
        record["updated_at"] = utc_now()
        record["metrics"] = metrics
        record["metrics_source"] = {
            "path": _path_for_record(metrics_path.resolve(), self.project_root),
            "sha256": sha256_file(metrics_path.resolve()),
        }
        if notes:
            record["notes"] = notes
        record["mlflow"]["error"] = _mirror_end(
            self.project_root, record, metrics, "completed"
        )
        _atomic_write_json(self.record_path(run_id), record)
        self.rebuild_ledger()
        return record

    def fail(
        self,
        run_id: str,
        category: str,
        reason: str,
        notes: str | None = None,
    ) -> dict[str, Any]:
        record = self.read(run_id)
        self._require_running(record)
        if category not in FAILURE_CATEGORIES:
            raise TrackingError(
                f"Unknown failure category {category!r}; expected "
                + ", ".join(sorted(FAILURE_CATEGORIES))
            )
        if not reason.strip():
            raise TrackingError("Failure reason cannot be empty")
        record["status"] = "failed"
        record["updated_at"] = utc_now()
        record["failure"] = {
            "category": category,
            "reason": reason.strip(),
            "recorded_at": record["updated_at"],
        }
        if notes:
            record["notes"] = notes
        record["mlflow"]["error"] = _mirror_end(
            self.project_root, record, None, "failed"
        )
        _atomic_write_json(self.record_path(run_id), record)
        self.rebuild_ledger()
        return record

    @staticmethod
    def _require_running(record: dict[str, Any]) -> None:
        if record.get("status") != "running":
            raise TrackingError(
                f"Run {record.get('run_id')} is {record.get('status')}; "
                "completed and failed records are immutable"
            )

    def rebuild_ledger(self) -> None:
        self.experiments_dir.mkdir(parents=True, exist_ok=True)
        temporary = self.ledger_path.with_suffix(".csv.tmp")
        with temporary.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=LEDGER_FIELDS,
                lineterminator="\n",
            )
            writer.writeheader()
            for record in self.list_records():
                writer.writerow(
                    {
                        "run_id": record["run_id"],
                        "run_family": record["run_family"],
                        "status": record["status"],
                        "created_at": record["created_at"],
                        "updated_at": record["updated_at"],
                        "config_path": record["config"]["path"],
                        "config_sha256": record["config"]["sha256"],
                        "seed": record.get("seed"),
                        "git_commit": record.get("git", {}).get("commit"),
                        "git_dirty": record.get("git", {}).get("dirty"),
                        "mlflow_run_id": record.get("mlflow", {}).get("run_id"),
                        "metrics_json": json.dumps(
                            record.get("metrics", {}),
                            sort_keys=True,
                            separators=(",", ":"),
                        ),
                        "failure_category": (
                            record.get("failure", {}) or {}
                        ).get("category"),
                    }
                )
        temporary.replace(self.ledger_path)
