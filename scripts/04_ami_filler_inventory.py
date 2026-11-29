#!/usr/bin/env python3
"""Characterize AMI IHM test filler prevalence from transcripts (no ASR)."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd

from whisper_filler_distill.data.references import DEFAULT_FILLERS

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORD_RE = re.compile(r"[A-Za-z]+(?:-[A-Za-z]+)?")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ami-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw" / "ami" / "ihm",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT
        / "data"
        / "processed"
        / "ami"
        / "ihm_test_filler_inventory.json",
    )
    args = parser.parse_args()
    shards = sorted(args.ami_dir.glob("test-*.parquet"))
    if not shards:
        raise SystemExit(f"No AMI test parquet shards under {args.ami_dir}")
    frame = pd.concat(
        [
            pd.read_parquet(
                shard,
                columns=["meeting_id", "speaker_id", "text", "begin_time", "end_time"],
            )
            for shard in shards
        ],
        ignore_index=True,
    )
    filler_counts: Counter[str] = Counter()
    surface = Counter()
    segment_with = 0
    total_words = 0
    examples = []
    for _, row in frame.iterrows():
        text = str(row["text"])
        words = [token.lower() for token in WORD_RE.findall(text)]
        total_words += len(words)
        hits = [token for token in words if token in DEFAULT_FILLERS]
        for token in WORD_RE.findall(text):
            if token.lower() in DEFAULT_FILLERS:
                surface[token] += 1
        if hits:
            segment_with += 1
            filler_counts.update(hits)
            if len(examples) < 8:
                examples.append(
                    {
                        "meeting_id": row["meeting_id"],
                        "speaker_id": row["speaker_id"],
                        "text": text,
                        "fillers": hits,
                        "duration": float(row["end_time"] - row["begin_time"]),
                    }
                )
    summary = {
        "dataset": "edinburghcstr/ami",
        "config": "ihm",
        "split": "test",
        "rows": int(len(frame)),
        "meetings": int(frame["meeting_id"].nunique()),
        "speakers": int(frame["speaker_id"].nunique()),
        "total_words": total_words,
        "segments_with_lexicon_fillers": segment_with,
        "segment_filler_rate": segment_with / len(frame),
        "filler_token_counts": dict(filler_counts),
        "surface_form_counts": dict(surface),
        "lexicon": sorted(DEFAULT_FILLERS),
        "note": "Transcript inventory only. No ASR model was run.",
        "examples": examples,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: summary[k] for k in [
        "rows", "meetings", "segments_with_lexicon_fillers", "segment_filler_rate", "filler_token_counts"
    ]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
