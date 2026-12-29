#!/usr/bin/env python3
"""Transcribe VoxMM train with the merged teacher (greedy, no prompt).

Resumable: rerun the same command after a disconnect and finished segments are
skipped. Decoding settings are stored next to the cache and must not change.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from whisper_filler_distill.data.manifest import read_jsonl
from whisper_filler_distill.eval.decode import greedy_decode, load_whisper
from whisper_filler_distill.tracking import sha256_file

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED = PROJECT_ROOT / "data" / "processed" / "voxmm"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="merged teacher directory")
    parser.add_argument(
        "--manifest", type=Path, default=PROCESSED / "manifests" / "train.jsonl"
    )
    parser.add_argument("--audio-dir", type=Path, default=PROCESSED / "wav")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    weights = Path(args.model) / "model.safetensors"
    settings = {
        "model": args.model,
        "model_sha256": sha256_file(weights) if weights.is_file() else None,
        "manifest_sha256": sha256_file(args.manifest),
        "decoding": "greedy, no prompt",
        "batch_size": args.batch_size,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    settings_path = args.output_dir / "settings.json"
    if settings_path.exists():
        if json.loads(settings_path.read_text(encoding="utf-8")) != settings:
            raise SystemExit(f"{settings_path} was made with other settings")
    else:
        settings_path.write_text(json.dumps(settings, indent=2) + "\n", "utf-8")

    cache = args.output_dir / "pseudo_labels.jsonl"
    done = _read_finished(cache)
    rows = read_jsonl(args.manifest)[: args.limit]
    # Similar durations together: a batch decodes until its longest transcript ends.
    todo = sorted(
        (r for r in rows if r["id"] not in done), key=lambda r: r["end"] - r["start"]
    )
    print(f"{len(done)} cached, {len(todo)} to transcribe", flush=True)
    if todo:
        model, processor = load_whisper(args.model)
        finished = len(done)
        with cache.open("a", encoding="utf-8", newline="\n") as out:
            for batch in greedy_decode(
                model, processor, todo, args.audio_dir, args.batch_size
            ):
                for row, hyp in batch:
                    record = {"id": row["id"], "pseudo_label": hyp}
                    out.write(json.dumps(record, ensure_ascii=False) + "\n")
                out.flush()
                finished += len(batch)
                print(f"{finished}/{len(rows)}", flush=True)

    metrics = {"segments": len(rows), "cache_sha256": sha256_file(cache), **settings}
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))
    return 0


def _read_finished(cache: Path) -> set[str]:
    """Ids already cached; a line cut off by a disconnect is removed."""
    if not cache.exists():
        return set()
    lines = cache.read_text(encoding="utf-8").split("\n")
    if lines[-1]:
        with cache.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write("".join(f"{line}\n" for line in lines[:-1]))
    return {json.loads(line)["id"] for line in lines[:-1]}


if __name__ == "__main__":
    raise SystemExit(main())
