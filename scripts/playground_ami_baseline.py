#!/usr/bin/env python3
"""Interactive AMI baseline playground.

This is the hand-off surface for producing the first report-ready AMI baseline
when a speech model stack is available. On this machine there is currently no
GPU and no torch/transformers install, so the default mode is a dry-run that:

1. defines the metric schema required by the research tracker
2. scores a tiny synthetic filler example with the frozen in-house scorer
3. writes a metrics JSON you can attach to `scripts/experiment.py finish`

When torch + transformers are installed, use `--mode whisper` to transcribe a
limited number of AMI rows for real (CPU or GPU).

Examples:
  python scripts/playground_ami_baseline.py
  python scripts/playground_ami_baseline.py --mode whisper --limit 2
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from whisper_filler_distill.eval.scorer import aggregate, score_transcripts

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = PROJECT_ROOT / "artifacts" / "playground" / "ami_baseline"


METRIC_SCHEMA = {
    "content.wer": "Normalized content WER (Whisper-like filler deletion allowed only here)",
    "verbatim.wer": "Verbatim lexical WER including fillers",
    "filler.precision": "Filler precision on frozen lexicon",
    "filler.recall": "Filler recall on frozen lexicon",
    "filler.f1": "Filler F1",
    "filler.insertions": "Count of inserted fillers",
    "filler.deletions": "Count of deleted fillers",
    "filler.substitutions": "Count of substituted fillers",
}


def corpus_metrics(scores: list) -> dict:
    """Micro-averaged corpus metrics; undefined (0/0) values are omitted."""
    corpus = aggregate(scores)
    metrics = {
        "content": {"wer": corpus["content_wer"]},
        "verbatim": {"wer": corpus["verbatim_wer"]},
        "filler": {
            "precision": corpus["filler_precision"],
            "recall": corpus["filler_recall"],
            "f1": corpus["filler_f1"],
            "insertions": corpus["filler_insertions"],
            "deletions": corpus["filler_deletions"],
            "substitutions": corpus["filler_substitutions"],
        },
    }
    return {
        group: {k: v for k, v in values.items() if v is not None}
        for group, values in metrics.items()
    }


def write_metrics(path: Path, metrics: dict, notes: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tracking_path = path.with_name(path.stem + ".tracking.json")
    tracking_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    notes = {**notes, "tracking_metrics_path": str(tracking_path)}
    payload = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "metric_schema": METRIC_SCHEMA,
        "metrics": metrics,
        "notes": notes,
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return tracking_path

def dry_run(output_dir: Path) -> Path:
    reference = "I um think we should uh wait"
    hypothesis = "I think we should wait"
    metrics = corpus_metrics([score_transcripts(reference, hypothesis)])
    out = output_dir / "metrics.dry_run.json"
    tracking = write_metrics(
        out,
        metrics,
        {
            "mode": "dry_run",
            "purpose": "Metric-schema and scorer rehearsal only; not a model result",
            "reference": reference,
            "hypothesis": hypothesis,
            "next_command": (
                "python scripts/playground_ami_baseline.py --mode whisper --limit 2"
            ),
            "experiment_finish_example": (
                "python scripts/experiment.py finish --run-id <RUN_ID> "
                f"--metrics {out.with_name(out.stem + '.tracking.json')}"
            ),
        },
    )
    print(f"Tracking metrics: {tracking}")
    return out


def whisper_run(output_dir: Path, limit: int) -> Path:
    try:
        import torch
        from transformers import pipeline
    except ImportError as exc:
        raise SystemExit(
            "torch/transformers are not installed. "
            "Install a speech stack in the project environment, then rerun with "
            "--mode whisper. Dry-run remains available without those packages."
        ) from exc

    ami_dir = PROJECT_ROOT / "data" / "raw" / "ami" / "ihm"
    shards = sorted(ami_dir.glob("test-*.parquet"))
    if not shards:
        raise SystemExit("AMI IHM test parquet shards not found under data/raw/ami/ihm")

    try:
        import pandas as pd
    except ImportError as exc:
        raise SystemExit(
            "pandas is required to read AMI parquet in whisper mode"
        ) from exc

    frame = pd.read_parquet(shards[0])
    # Common AMI HF columns vary; prefer text + audio array if present.
    text_col = next((c for c in ("text", "transcription", "transcript") if c in frame.columns), None)
    if text_col is None:
        raise SystemExit(f"Could not find a transcript column in {shards[0].name}")
    rows = frame.head(limit)
    device = 0 if torch.cuda.is_available() else -1
    asr = pipeline(
        "automatic-speech-recognition",
        model="openai/whisper-small.en",
        device=device,
    )

    scores = []
    for _index, row in rows.iterrows():
        audio = row.get("audio")
        if not isinstance(audio, dict) or "array" not in audio:
            raise SystemExit(
                "Parquet rows do not expose audio.array; adjust the playground "
                "for your local AMI schema."
            )
        hyp = asr({"array": audio["array"], "sampling_rate": audio.get("sampling_rate", 16000)})
        text = hyp["text"] if isinstance(hyp, dict) else str(hyp)
        score = score_transcripts(str(row[text_col]), text)
        scores.append(score)

    metrics = corpus_metrics(scores)
    metrics |= {
        "efficiency": {
            "examples": float(len(scores)),
            "cuda": 1.0 if torch.cuda.is_available() else 0.0,
        },
    }
    out = output_dir / "metrics.whisper.json"
    tracking = write_metrics(
        out,
        metrics,
        {
            "mode": "whisper",
            "model": "openai/whisper-small.en",
            "limit": limit,
            "device": "cuda" if torch.cuda.is_available() else "cpu",
            "shard": str(shards[0]),
        },
    )
    print(f"Tracking metrics: {tracking}")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["dry_run", "whisper"], default="dry_run")
    parser.add_argument("--limit", type=int, default=2)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    if args.mode == "dry_run":
        path = dry_run(args.output_dir)
    else:
        path = whisper_run(args.output_dir, args.limit)

    print(path.read_text(encoding="utf-8"))
    print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
