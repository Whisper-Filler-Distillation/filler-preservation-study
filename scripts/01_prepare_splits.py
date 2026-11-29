#!/usr/bin/env python3
"""Create deterministic video-level train/validation manifests from VoxMM Dev."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from whisper_filler_distill.data.splits import (
    UtteranceLevelSplitError,
    load_dev_video_stats,
    refuse_utterance_level_split,
    stratified_video_split,
)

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
        default=PROJECT_ROOT / "data" / "processed" / "voxmm" / "splits",
    )
    parser.add_argument("--seed", type=int, default=640)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument(
        "--unit",
        default="video",
        help="Split unit. Only 'video' is allowed.",
    )
    args = parser.parse_args()

    try:
        refuse_utterance_level_split(args.unit)
    except UtteranceLevelSplitError as exc:
        raise SystemExit(str(exc)) from exc

    videos = load_dev_video_stats(args.drop)
    train_ids, val_ids = stratified_video_split(
        videos,
        seed=args.seed,
        validation_fraction=args.validation_fraction,
    )
    by_id = {video.video_id: video for video in videos}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "seed": args.seed,
        "validation_fraction": args.validation_fraction,
        "unit": "video",
        "official_test_locked": True,
        "official_test_inspected": False,
        "train_video_ids": train_ids,
        "validation_video_ids": val_ids,
        "train_count": len(train_ids),
        "validation_count": len(val_ids),
        "domain_mix": {
            "train": _domain_mix(train_ids, by_id),
            "validation": _domain_mix(val_ids, by_id),
        },
    }
    path = args.output_dir / "train_validation_by_video.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "manifest": str(path),
        "train_count": len(train_ids),
        "validation_count": len(val_ids),
        "domains_train": manifest["domain_mix"]["train"],
        "domains_validation": manifest["domain_mix"]["validation"],
    }, indent=2))
    return 0


def _domain_mix(ids: list[str], by_id: dict) -> dict[str, int]:
    mix: dict[str, int] = {}
    for video_id in ids:
        domain = by_id[video_id].domain
        mix[domain] = mix.get(domain, 0) + 1
    return dict(sorted(mix.items()))


if __name__ == "__main__":
    raise SystemExit(main())
