#!/usr/bin/env python3
"""Audit local VoxMM WAVs for development IDs without inspecting Test transcripts."""

from __future__ import annotations

import argparse
import csv
import io
import json
import wave
from datetime import UTC, datetime
from pathlib import Path
from zipfile import ZipFile

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--drop",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw" / "large-dataset",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "voxmm" / "full_audit",
    )
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    with ZipFile(args.drop / "vmm_split.zip") as splits:
        dev_ids = [
            line.strip()
            for line in splits.read("split/train.txt").decode().splitlines()
            if line.strip()
        ]
        test_ids = [
            line.strip()
            for line in splits.read("split/test.txt").decode().splitlines()
            if line.strip()
        ]
    if args.limit:
        dev_ids = dev_ids[: args.limit]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    with ZipFile(args.drop / "vmm_wav.zip") as wav_zip, ZipFile(
        args.drop / "vmm_metadata.zip"
    ) as meta_zip:
        wavs = {
            Path(name).stem: name
            for name in wav_zip.namelist()
            if name.endswith(".wav")
        }
        metas = {
            Path(name).stem
            for name in meta_zip.namelist()
            if name.endswith(".json")
        }
        for video_id in dev_ids:
            row = {
                "video_id": video_id,
                "split": "development",
                "status": "ok",
                "failure_reason": "",
                "duration_seconds": "",
                "sample_rate": "",
                "channels": "",
                "has_metadata": video_id in metas,
            }
            try:
                if video_id not in wavs:
                    row["status"] = "missing_wav"
                    row["failure_reason"] = "absent from vmm_wav.zip"
                else:
                    raw = wav_zip.read(wavs[video_id])
                    with wave.open(io.BytesIO(raw), "rb") as handle:
                        rate = handle.getframerate()
                        channels = handle.getnchannels()
                        duration = round(handle.getnframes() / rate, 3)
                    row.update(
                        {
                            "duration_seconds": duration,
                            "sample_rate": rate,
                            "channels": channels,
                        }
                    )
                    if rate != 16000 or channels != 1:
                        row["status"] = "unexpected_format"
                        row["failure_reason"] = f"{rate}Hz {channels}ch"
                    if video_id not in metas:
                        row["status"] = "missing_metadata"
                        row["failure_reason"] = "wav present but metadata missing"
            except Exception as exc:  # noqa: BLE001
                row["status"] = "failed"
                row["failure_reason"] = str(exc)
            rows.append(row)

    report = args.output_dir / "download_report.csv"
    with report.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    ok = sum(row["status"] == "ok" for row in rows)
    audit = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "pilot": False,
        "source_archive": str(args.drop / "vmm_wav.zip"),
        "split": "development_only",
        "requested": len(dev_ids),
        "ok": ok,
        "usable_video_rate": ok / len(rows) if rows else 0.0,
        "status_counts": {
            status: sum(row["status"] == status for row in rows)
            for status in sorted({row["status"] for row in rows})
        },
        "total_duration_hours": round(
            sum(float(row["duration_seconds"] or 0) for row in rows) / 3600,
            3,
        ),
        "official_test_ids_counted": len(test_ids),
        "official_test_inspected": False,
        "failed_url_list": [row for row in rows if row["status"] != "ok"],
    }
    (args.output_dir / "data_audit.json").write_text(
        json.dumps(audit, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(audit, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
