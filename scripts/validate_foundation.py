#!/usr/bin/env python3
"""Validate the project foundation without running scientific experiments."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_FAMILIES = {"B0", "B1", "B2", "B3", "R1", "R2", "R3", "R4", "R5"}
REQUIRED_PATHS = [
    "README.md",
    "TODO.md",
    "AGENTS.md",
    "CLAUDE.md",
    "DATA_DOWNLOAD.md",
    "pyproject.toml",
    "requirements.lock",
    "docs/SETUP.md",
    "docs/COLLABORATION.md",
    "docs/EXPERIMENT_TRACKING.md",
    "docs/research/DECISIONS.md",
    "docs/research/FAILURES.md",
    "docs/research/LITERATURE_LEDGER.md",
    "docs/research/WEEKLY_STATUS.md",
    "experiments/ledger.csv",
    "scripts/experiment.py",
    "scripts/sync_agent_skills.py",
]


def nested_values(value: Any, key: str) -> list[Any]:
    found: list[Any] = []
    if isinstance(value, dict):
        for child_key, child in value.items():
            if child_key == key:
                found.append(child)
            found.extend(nested_values(child, key))
    elif isinstance(value, list):
        for child in value:
            found.extend(nested_values(child, key))
    return found


def main() -> int:
    errors: list[str] = []
    warnings: list[str] = []

    for relative in REQUIRED_PATHS:
        if not (PROJECT_ROOT / relative).is_file():
            errors.append(f"missing required file: {relative}")

    families: set[str] = set()
    for path in sorted((PROJECT_ROOT / "configs" / "experiments").glob("*.yaml")):
        try:
            config = yaml.safe_load(path.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError) as exc:
            errors.append(f"invalid config {path.name}: {exc}")
            continue
        if not isinstance(config, dict):
            errors.append(f"config is not an object: {path.name}")
            continue
        family = str(config.get("run_family", ""))
        families.add(family)
        if family != path.stem:
            errors.append(
                f"config family/path mismatch: {path.name} contains {family!r}"
            )
        locks = nested_values(config, "official_test_locked")
        if not locks or any(value is not True for value in locks):
            errors.append(f"official Test is not explicitly locked: {path.name}")
    if families != EXPECTED_FAMILIES:
        errors.append(
            "experiment config set differs: "
            f"expected {sorted(EXPECTED_FAMILIES)}, found {sorted(families)}"
        )

    records_dir = PROJECT_ROOT / "experiments" / "records"
    for path in records_dir.glob("*.json"):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"invalid experiment record {path.name}: {exc}")
            continue
        if record.get("schema_version") != 1:
            errors.append(f"unsupported record schema: {path.name}")
        if record.get("status") not in {"running", "completed", "failed"}:
            errors.append(f"invalid record status: {path.name}")

    skill_check = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "sync_agent_skills.py"),
            "--check",
        ],
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    if skill_check.returncode != 0:
        errors.append("agent skill validation failed: " + skill_check.stdout.strip())

    ami_manifest = PROJECT_ROOT / "data" / "raw" / "ami" / "download_manifest.json"
    if ami_manifest.is_file():
        shards = list((ami_manifest.parent / "ihm").glob("test-*.parquet"))
        if len(shards) != 4:
            errors.append(f"AMI manifest exists but found {len(shards)}/4 test shards")
    else:
        warnings.append("AMI download manifest is absent (allowed on a fresh clone)")

    voxmm_metadata_dir = PROJECT_ROOT / "data" / "raw" / "voxmm" / "metadata"
    voxmm_drop = PROJECT_ROOT / "data" / "raw" / "large-dataset"
    voxmm_metadata_zip = voxmm_drop / "vmm_metadata.zip"
    voxmm_split_zip = voxmm_drop / "vmm_split.zip"
    if voxmm_metadata_dir.is_dir():
        pass
    elif voxmm_metadata_zip.is_file() and voxmm_split_zip.is_file():
        audit = PROJECT_ROOT / "data" / "processed" / "voxmm" / "full_audit" / "data_audit.json"
        if audit.is_file():
            warnings.append(
                "VoxMM archives present under data/raw/large-dataset/; "
                "Dev usable-audio audit found at data/processed/voxmm/full_audit/"
            )
        else:
            warnings.append(
                "VoxMM archives present under data/raw/large-dataset/; "
                "controlled prepare/extract and usable-audio audit remain pending"
            )
    else:
        warnings.append("VoxMM metadata is not available; primary data remains blocked")

    for warning in warnings:
        print(f"WARNING: {warning}")
    for error in errors:
        print(f"ERROR: {error}", file=sys.stderr)

    if errors:
        print(f"Foundation validation failed with {len(errors)} error(s).")
        return 1
    print(
        f"Foundation validation passed: {len(EXPECTED_FAMILIES)} configs, "
        "4 portable skills, official Test locked."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
