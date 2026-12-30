#!/usr/bin/env python3
"""Build train/validation segment manifests and extract their video WAVs.

Reads only Dev videos from the frozen split; official Test stays locked.
Outputs go under ignored data/processed/voxmm/.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import yaml

from whisper_filler_distill.data.manifest import build_segment_rows

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED = PROJECT_ROOT / "data" / "processed" / "voxmm"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--drop", type=Path, default=PROJECT_ROOT / "data" / "raw" / "large-dataset"
    )
    parser.add_argument(
        "--splits",
        type=Path,
        default=PROCESSED / "splits" / "train_validation_by_video.json",
    )
    parser.add_argument(
        "--config", type=Path, default=PROJECT_ROOT / "configs" / "data.yaml"
    )
    parser.add_argument("--output-dir", type=Path, default=PROCESSED / "manifests")
    parser.add_argument("--audio-dir", type=Path, default=PROCESSED / "wav")
    parser.add_argument("--skip-audio", action="store_true")
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    splits = json.loads(args.splits.read_text(encoding="utf-8"))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    summary = {"config": str(args.config), "splits": str(args.splits)}
    for split, key in (
        ("train", "train_video_ids"),
        ("validation", "validation_video_ids"),
    ):
        rows, counts = build_segment_rows(
            args.drop, splits[key], split, config["filters"]
        )
        path = args.output_dir / f"{split}.jsonl"
        with path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        summary[split] = {
            "manifest": str(path),
            "videos": len(splits[key]),
            "segments_after_each_filter": counts,
            "hours": round(sum(r["end"] - r["start"] for r in rows) / 3600, 2),
        }

    if not args.skip_audio:
        wanted = set(splits["train_video_ids"]) | set(splits["validation_video_ids"])
        args.audio_dir.mkdir(parents=True, exist_ok=True)
        with ZipFile(args.drop / "vmm_wav.zip") as wav_zip:
            names = {Path(n).stem: n for n in wav_zip.namelist() if n.endswith(".wav")}
            missing = sorted(wanted - names.keys())
            for video_id in sorted(wanted & names.keys()):
                target = args.audio_dir / f"{video_id}.wav"
                if not target.exists():
                    target.write_bytes(wav_zip.read(names[video_id]))
        summary["audio"] = {"dir": str(args.audio_dir), "missing": missing}

    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
