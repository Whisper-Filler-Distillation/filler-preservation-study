from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LINK_PATTERN = re.compile(r"\[[^\]]+\]\(([^)]+)\)")


def test_local_markdown_links_resolve() -> None:
    markdown_files = [
        *PROJECT_ROOT.glob("*.md"),
        *(PROJECT_ROOT / "docs").rglob("*.md"),
        *(PROJECT_ROOT / "agent-skills").rglob("*.md"),
    ]
    broken = []
    for path in markdown_files:
        for target in LINK_PATTERN.findall(path.read_text(encoding="utf-8")):
            if target.startswith(("http://", "https://", "#")):
                continue
            relative = target.split("#", 1)[0]
            if relative and not (path.parent / relative).exists():
                broken.append(f"{path.relative_to(PROJECT_ROOT)} -> {target}")
    assert not broken, "Broken Markdown links:\n" + "\n".join(broken)


def test_skill_adapters_have_no_drift() -> None:
    result = subprocess.run(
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
    assert result.returncode == 0, result.stdout
    assert "4 skills validated" in result.stdout


def test_report_evidence_generation(tmp_path: Path) -> None:
    records = tmp_path / "records"
    records.mkdir()
    completed = {
        "run_id": "success-R1",
        "run_family": "R1",
        "status": "completed",
        "created_at": "2026-01-01T00:00:00+00:00",
        "config": {"path": "R1.yaml", "sha256": "a" * 64},
        "datasets": [{"path": "data.json", "sha256": "b" * 64}],
        "git": {"commit": "abc", "dirty": False},
        "metrics": {"content.wer": 10.0, "filler.recall": 0.6},
        "metrics_source": {"path": "metrics.json", "sha256": "c" * 64},
    }
    failed = {
        "run_id": "failed-R4",
        "run_family": "R4",
        "status": "failed",
        "created_at": "2026-01-01T00:00:01+00:00",
        "config": {"path": "R4.yaml", "sha256": "d" * 64},
        "datasets": [],
        "git": {"commit": "abc", "dirty": True},
        "metrics": {},
        "failure": {"category": "training", "reason": "synthetic OOM"},
    }
    (records / "success.json").write_text(json.dumps(completed), encoding="utf-8")
    (records / "failed.json").write_text(json.dumps(failed), encoding="utf-8")
    output = tmp_path / "evidence.md"

    result = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "build_report_evidence.py"),
            "--records-dir",
            str(records),
            "--output",
            str(output),
        ],
        check=False,
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0, result.stderr
    text = output.read_text(encoding="utf-8")
    assert "Completed: 1" in text
    assert "Failed: 1" in text
    assert "success-R1" in text
    assert "synthetic OOM" in text


def test_foundation_validator() -> None:
    result = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "scripts" / "validate_foundation.py")],
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    assert result.returncode == 0, result.stdout
    assert "Foundation validation passed" in result.stdout
