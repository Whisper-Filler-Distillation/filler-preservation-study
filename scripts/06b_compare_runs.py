#!/usr/bin/env python3
"""Paired video-level bootstrap between two hypotheses.jsonl files of 06_eval.py."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from whisper_filler_distill.data.manifest import read_jsonl
from whisper_filler_distill.eval.bootstrap import cluster_counts, paired_comparison
from whisper_filler_distill.eval.scorer import score_transcripts

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MANIFESTS = PROJECT_ROOT / "data" / "processed" / "voxmm" / "manifests"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", type=Path, required=True, help="reference system")
    parser.add_argument("--b", type=Path, required=True, help="compared system")
    parser.add_argument("--manifest", type=Path, default=MANIFESTS / "validation.jsonl")
    parser.add_argument("--resamples", type=int, default=10000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    refs = {r["id"]: r for r in read_jsonl(args.manifest)}
    systems = [
        {r["id"]: r["hypothesis"] for r in read_jsonl(path)}
        for path in (args.a, args.b)
    ]
    for path, hyps in zip((args.a, args.b), systems, strict=True):
        if hyps.keys() != refs.keys():
            raise SystemExit(f"{path} does not cover exactly the manifest segments")
    clusters = [r["video_id"] for r in refs.values()]
    videos = sorted(set(clusters))
    counts = [
        cluster_counts(
            [score_transcripts(r["verbatim_ref"], hyps[i]) for i, r in refs.items()],
            clusters,
            videos,
        )
        for hyps in systems
    ]
    report = {
        "a": str(args.a),
        "b": str(args.b),
        "videos": len(videos),
        "segments": len(refs),
        "resamples": args.resamples,
        "metrics": paired_comparison(*counts, resamples=args.resamples),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
