#!/usr/bin/env python3
"""Decode a manifest (greedy by default) and score it with the frozen scorer.

Zero-shot (B0-pre):  --model openai/whisper-small.en
Teacher gate (B0):   --model artifacts/runs/<id>/merged --gate-recall 0.5
Decoding control:    --num-beams 5, or --prompt "Um, uh, ..."
Writes hypotheses.jsonl and metrics.json under --output-dir.
Video-level bootstrap intervals: scripts/06b_compare_runs.py.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from whisper_filler_distill.data.manifest import read_jsonl
from whisper_filler_distill.eval.decode import greedy_decode, load_whisper
from whisper_filler_distill.eval.normalizer import SCORER_CONFIG, load_scorer_config
from whisper_filler_distill.eval.scorer import aggregate, score_transcripts

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED = PROJECT_ROOT / "data" / "processed" / "voxmm"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--manifest", type=Path, default=PROCESSED / "manifests" / "validation.jsonl"
    )
    parser.add_argument("--audio-dir", type=Path, default=PROCESSED / "wav")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-beams", type=int, default=1)
    parser.add_argument("--prompt", help="initial prompt (decoding control)")
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--gate-recall", type=float, help="report pass/fail against this recall"
    )
    args = parser.parse_args()

    model, processor = load_whisper(args.model)
    rows = read_jsonl(args.manifest)[: args.limit]
    config = load_scorer_config()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = []
    with (args.output_dir / "hypotheses.jsonl").open("w", encoding="utf-8") as out:
        for batch in greedy_decode(
            model,
            processor,
            rows,
            args.audio_dir,
            args.batch_size,
            num_beams=args.num_beams,
            prompt=args.prompt,
        ):
            for row, hyp in batch:
                result = score_transcripts(row["verbatim_ref"], hyp, config=config)
                results.append(result)
                out.write(
                    json.dumps(
                        {
                            "id": row["id"],
                            "video_id": row["video_id"],
                            "hypothesis": hyp,
                            "filler_recall": result.filler_recall,
                            "content_wer": result.content_wer,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            print(f"{len(results)}/{len(rows)}", flush=True)

    metrics = {
        "model": args.model,
        "manifest": str(args.manifest),
        "decoding": (
            ("greedy" if args.num_beams == 1 else f"beam {args.num_beams}")
            + (f", prompt: {args.prompt}" if args.prompt else ", no prompt")
        ),
        "scorer_config": str(SCORER_CONFIG),
        "scorer_schema_version": config.schema_version,
        "filler_matching": config.filler_matching,
        **aggregate(results),
    }
    if args.gate_recall is not None:
        recall = metrics.get("filler_recall")
        metrics["gate"] = {
            "min_recall": args.gate_recall,
            "passed": recall is not None and recall >= args.gate_recall,
        }
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
