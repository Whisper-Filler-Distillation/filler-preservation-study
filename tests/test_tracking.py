from __future__ import annotations

import csv
import json
import subprocess
from pathlib import Path

import pytest

import whisper_filler_distill.tracking as tracking
from whisper_filler_distill.tracking import (
    ExperimentStore,
    TrackingError,
    capture_git_state,
    sha256_file,
)


def write_config(root: Path, family: str = "R1") -> Path:
    path = root / "configs" / f"{family}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"schema_version: 1\nrun_family: {family}\nseed: 640\n",
        encoding="utf-8",
    )
    return path


def disable_real_mlflow(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        tracking,
        "_mirror_start",
        lambda project_root, record, config: (
            "fake-mlflow-run",
            "sqlite:///fake.db",
            None,
        ),
    )
    monkeypatch.setattr(
        tracking,
        "_mirror_end",
        lambda project_root, record, metrics, status: None,
    )


def test_success_lifecycle_hashes_and_ledger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    disable_real_mlflow(monkeypatch)
    config = write_config(tmp_path)
    manifest = tmp_path / "data_manifest.json"
    manifest.write_text('{"dataset":"fixture"}\n', encoding="utf-8")
    metrics = tmp_path / "metrics.json"
    metrics.write_text(
        json.dumps(
            {
                "content": {"wer": 9.5},
                "filler": {"precision": 0.7, "recall": 0.6, "f1": 0.646},
            }
        ),
        encoding="utf-8",
    )

    store = ExperimentStore(tmp_path)
    record = store.start(
        run_family="R1",
        config_path=config,
        command="python train.py --run R1",
        manifests=[manifest],
        run_id="20260101T000000Z-R1-00000001",
    )

    assert record["status"] == "running"
    assert record["seed"] == 640
    assert record["config"]["sha256"] == sha256_file(config)
    assert record["datasets"][0]["sha256"] == sha256_file(manifest)
    assert record["mlflow"]["run_id"] == "fake-mlflow-run"

    completed = store.finish(record["run_id"], metrics, "Synthetic validation")
    assert completed["status"] == "completed"
    assert completed["metrics"]["content.wer"] == 9.5
    assert completed["metrics"]["filler.recall"] == 0.6

    with pytest.raises(TrackingError, match="immutable"):
        store.finish(record["run_id"], metrics)
    with pytest.raises(TrackingError, match="already exists"):
        store.start(
            run_family="R1",
            config_path=config,
            command="python train.py --run R1",
            run_id=record["run_id"],
        )

    with store.ledger_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    assert rows[0]["status"] == "completed"
    assert rows[0]["run_id"] == record["run_id"]


def test_failure_lifecycle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    disable_real_mlflow(monkeypatch)
    config = write_config(tmp_path, "R4")
    store = ExperimentStore(tmp_path)
    record = store.start(
        run_family="R4",
        config_path=config,
        command="python train.py --run R4",
        run_id="20260101T000001Z-R4-00000002",
    )
    failed = store.fail(
        record["run_id"],
        "training",
        "Synthetic out-of-memory failure",
    )
    assert failed["status"] == "failed"
    assert failed["failure"]["category"] == "training"
    assert "out-of-memory" in failed["failure"]["reason"]

    with pytest.raises(TrackingError, match="immutable"):
        store.fail(record["run_id"], "training", "retry")


def test_rejects_non_numeric_metrics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    disable_real_mlflow(monkeypatch)
    config = write_config(tmp_path)
    metrics = tmp_path / "metrics.json"
    metrics.write_text('{"wer":"nine"}', encoding="utf-8")
    store = ExperimentStore(tmp_path)
    record = store.start(
        run_family="R1",
        config_path=config,
        command="python train.py",
        run_id="20260101T000002Z-R1-00000003",
    )
    with pytest.raises(TrackingError, match="must be numeric"):
        store.finish(record["run_id"], metrics)
    assert store.read(record["run_id"])["status"] == "running"


def test_mlflow_unavailable_preserves_local_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = write_config(tmp_path)
    monkeypatch.setattr(tracking, "_mlflow_client", lambda project_root: (None, None))
    store = ExperimentStore(tmp_path)
    record = store.start(
        run_family="R1",
        config_path=config,
        command="python train.py",
        run_id="20260101T000003Z-R1-00000004",
    )
    assert record["status"] == "running"
    assert record["mlflow"]["run_id"] is None
    assert "not installed" in record["mlflow"]["error"]
    assert store.record_path(record["run_id"]).is_file()


def test_captures_clean_and_dirty_git_state(tmp_path: Path) -> None:
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    subprocess.run(
        ["git", "-C", str(tmp_path), "config", "user.email", "test@example.com"],
        check=True,
    )
    subprocess.run(
        ["git", "-C", str(tmp_path), "config", "user.name", "Test User"],
        check=True,
    )
    tracked = tmp_path / "tracked.txt"
    tracked.write_text("one\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(tmp_path), "add", "tracked.txt"], check=True)
    subprocess.run(
        ["git", "-C", str(tmp_path), "commit", "-qm", "fixture"], check=True
    )

    clean = capture_git_state(tmp_path)
    assert clean["available"] is True
    assert clean["dirty"] is False
    assert clean["commit"]

    tracked.write_text("two\n", encoding="utf-8")
    dirty = capture_git_state(tmp_path)
    assert dirty["dirty"] is True
    assert dirty["diff_sha256"] != clean["diff_sha256"]
