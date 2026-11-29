#!/usr/bin/env python3
"""Extract and audit local VoxMM WAVs from data/raw/large-dataset.

Use this when the authorized archives are already present. It does not call
yt-dlp and never inspects official Test transcripts.
"""

from __future__ import annotations

import argparse
import csv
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
        default=PROJECT_ROOT / "data" / "processed" / "voxmm" / "pilot",
    )
    parser.add_argument("--limit", type=int, default=5)
    args = parser.parse_args()

    with ZipFile(args.drop / "vmm_split.zip") as splits:
        dev_ids = [
            line.strip()
            for line in splits.read("split/train.txt").decode().splitlines()
            if line.strip()
        ]
        test_ids = {
            line.strip()
            for line in splits.read("split/test.txt").decode().splitlines()
            if line.strip()
        }
    selected = [video_id for video_id in dev_ids if video_id not in test_ids][: args.limit]

    wav_dir = args.output_dir / "wav"
    meta_dir = args.output_dir / "metadata"
    wav_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    with ZipFile(args.drop / "vmm_wav.zip") as wav_zip, ZipFile(
        args.drop / "vmm_metadata.zip"
    ) as meta_zip:
        available = {
            Path(name).stem: name
            for name in wav_zip.namelist()
            if name.endswith(".wav")
        }
        for video_id in selected:
            row = {
                "video_id": video_id,
                "source": "local_vmm_wav.zip",
                "status": "ok",
                "failure_reason": "",
                "duration_seconds": "",
                "sample_rate": "",
                "channels": "",
                "path": "",
            }
            try:
                if video_id not in available:
                    row["status"] = "missing_wav"
                    row["failure_reason"] = "not present in vmm_wav.zip"
                else:
                    destination = wav_dir / f"{video_id}.wav"
                    destination.write_bytes(wav_zip.read(available[video_id]))
                    with wave.open(str(destination), "rb") as handle:
                        rate = handle.getframerate()
                        channels = handle.getnchannels()
                        duration = round(handle.getnframes() / rate, 3)
                    row.update(
                        {
                            "duration_seconds": duration,
                            "sample_rate": rate,
                            "channels": channels,
                            "path": str(destination),
                        }
                    )
                    if rate != 16000 or channels != 1:
                        row["status"] = "unexpected_format"
                        row["failure_reason"] = f"{rate}Hz {channels}ch"
                    (meta_dir / f"{video_id}.json").write_bytes(
                        meta_zip.read(f"metadata/{video_id}.json")
                    )
            except Exception as exc:  # noqa: BLE001 - pilot must record failures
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
        "pilot": True,
        "source_archive": str(args.drop / "vmm_wav.zip"),
        "split": "development_only",
        "requested": len(selected),
        "ok": ok,
        "usable_video_rate": ok / len(rows) if rows else 0.0,
        "official_test_inspected": False,
        "rows": rows,
    }
    (args.output_dir / "data_audit.json").write_text(
        json.dumps(audit, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(audit, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
