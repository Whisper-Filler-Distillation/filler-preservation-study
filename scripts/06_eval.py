#!/usr/bin/env python3
"""Greedy-decode a manifest and score it with the frozen scorer.

Zero-shot (B0-pre):  --model openai/whisper-small.en
Teacher gate (B0):   --model artifacts/runs/<id>/merged --gate-recall 0.5
Writes hypotheses.jsonl and metrics.json under --output-dir.
Video-level bootstrap intervals are not computed here yet.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from whisper_filler_distill.data.manifest import load_segment_audio, read_jsonl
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
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--gate-recall", type=float, help="report pass/fail against this recall"
    )
    args = parser.parse_args()

    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    processor = WhisperProcessor.from_pretrained(args.model)
    model = WhisperForConditionalGeneration.from_pretrained(
        args.model, torch_dtype=dtype
    )
    model.to(device).eval()

    rows = read_jsonl(args.manifest)[: args.limit]
    config = load_scorer_config()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = []
    with (args.output_dir / "hypotheses.jsonl").open("w", encoding="utf-8") as out:
        for i in range(0, len(rows), args.batch_size):
            chunk = rows[i : i + args.batch_size]
            audio = [load_segment_audio(args.audio_dir, r) for r in chunk]
            features = processor.feature_extractor(
                audio, sampling_rate=16000, return_tensors="pt"
            ).input_features.to(device, dtype)
            with torch.no_grad():
                ids = model.generate(
                    features, num_beams=1, do_sample=False, max_new_tokens=440
                )
            hyps = processor.batch_decode(ids, skip_special_tokens=True)
            for row, hyp in zip(chunk, hyps, strict=True):
                result = score_transcripts(row["verbatim_ref"], hyp, config=config)
                results.append(result)
                out.write(
                    json.dumps(
                        {
                            "id": row["id"],
                            "video_id": row["video_id"],
                            "hypothesis": hyp.strip(),
                            "filler_recall": result.filler_recall,
                            "content_wer": result.content_wer,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            print(f"{min(i + args.batch_size, len(rows))}/{len(rows)}", flush=True)

    metrics = {
        "model": args.model,
        "manifest": str(args.manifest),
        "decoding": "greedy, no prompt",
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
