"""Command-line interface for local experiment records."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .tracking import (
    FAILURE_CATEGORIES,
    RUN_FAMILIES,
    ExperimentStore,
    TrackingError,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="research-exp",
        description="Track research runs locally and mirror them to MLflow.",
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        help="Project root (normally detected from the wrapper script).",
    )
    subparsers = parser.add_subparsers(dest="action", required=True)

    start = subparsers.add_parser("start", help="Create an immutable run ID.")
    start.add_argument("--run-family", required=True, choices=sorted(RUN_FAMILIES))
    start.add_argument("--config", type=Path, required=True)
    start.add_argument("--command", required=True)
    start.add_argument("--seed", type=int)
    start.add_argument("--manifest", type=Path, action="append", default=[])
    start.add_argument("--notes")

    finish = subparsers.add_parser("finish", help="Complete a running record.")
    finish.add_argument("--run-id", required=True)
    finish.add_argument("--metrics", type=Path, required=True)
    finish.add_argument("--notes")

    fail = subparsers.add_parser("fail", help="Record a failed run.")
    fail.add_argument("--run-id", required=True)
    fail.add_argument("--category", required=True, choices=sorted(FAILURE_CATEGORIES))
    fail.add_argument("--reason", required=True)
    fail.add_argument("--notes")

    status = subparsers.add_parser("status", help="List recorded runs.")
    status.add_argument("--json", action="store_true", dest="as_json")

    compare = subparsers.add_parser("compare", help="Compare completed runs.")
    compare.add_argument("--run-family", choices=sorted(RUN_FAMILIES))
    compare.add_argument("--run-id", action="append", default=[])
    compare.add_argument("--json", action="store_true", dest="as_json")

    return parser


def _default_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _print_status(records: list[dict]) -> None:
    if not records:
        print("No experiment records.")
        return
    print(f"{'RUN ID':38} {'FAMILY':7} {'STATUS':10} UPDATED")
    for record in records:
        print(
            f"{record['run_id']:38} "
            f"{record['run_family']:7} "
            f"{record['status']:10} "
            f"{record['updated_at']}"
        )


def _selected_for_compare(
    records: list[dict], family: str | None, run_ids: list[str]
) -> list[dict]:
    selected = [record for record in records if record["status"] == "completed"]
    if family:
        selected = [
            record for record in selected if record["run_family"] == family.upper()
        ]
    if run_ids:
        requested = set(run_ids)
        selected = [record for record in selected if record["run_id"] in requested]
        missing = requested - {record["run_id"] for record in selected}
        if missing:
            raise TrackingError(
                "Unknown or incomplete run IDs: " + ", ".join(sorted(missing))
            )
    return selected


def _print_comparison(records: list[dict]) -> None:
    if not records:
        print("No completed runs match the selection.")
        return
    metric_names = sorted(
        {name for record in records for name in record.get("metrics", {})}
    )
    print("run_id,run_family," + ",".join(metric_names))
    for record in records:
        values = [
            str(record.get("metrics", {}).get(name, "")) for name in metric_names
        ]
        print(
            f"{record['run_id']},{record['run_family']}," + ",".join(values)
        )


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    project_root = (args.project_root or _default_project_root()).resolve()
    store = ExperimentStore(project_root)

    try:
        if args.action == "start":
            record = store.start(
                run_family=args.run_family,
                config_path=args.config,
                command=args.command,
                seed=args.seed,
                manifests=args.manifest,
                notes=args.notes,
            )
            print(record["run_id"])
            if record["mlflow"]["error"]:
                print(
                    f"MLflow note: {record['mlflow']['error']}",
                    file=sys.stderr,
                )
            return 0

        if args.action == "finish":
            record = store.finish(args.run_id, args.metrics, args.notes)
            print(f"Completed {record['run_id']}")
            return 0

        if args.action == "fail":
            record = store.fail(
                args.run_id, args.category, args.reason, args.notes
            )
            print(f"Recorded failure for {record['run_id']}")
            return 0

        records = store.list_records()
        if args.action == "status":
            if args.as_json:
                print(json.dumps(records, indent=2, sort_keys=True))
            else:
                _print_status(records)
            return 0

        if args.action == "compare":
            selected = _selected_for_compare(
                records, args.run_family, args.run_id
            )
            if args.as_json:
                print(json.dumps(selected, indent=2, sort_keys=True))
            else:
                _print_comparison(selected)
            return 0
    except TrackingError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    parser.error(f"Unhandled action: {args.action}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
