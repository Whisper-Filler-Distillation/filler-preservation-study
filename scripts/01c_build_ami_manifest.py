#!/usr/bin/env python3
"""Turn the AMI IHM test shards into the manifest and WAV layout of 06_eval.py.

AMI stores one clip per row. The clips of a meeting are joined into one WAV and
``video_id`` holds the meeting id, so scoring and the cluster bootstrap run unchanged
and resample meetings. Get the shards first: scripts/00_download_ami.py --download
"""

from __future__ import annotations

import argparse
import io
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RATE = 16000


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ami-dir", type=Path, default=PROJECT_ROOT / "data" / "raw" / "ami" / "ihm"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=PROJECT_ROOT / "data" / "processed" / "ami"
    )
    args = parser.parse_args()
    shards = sorted(args.ami_dir.glob("test-*.parquet"))
    if not shards:
        raise SystemExit(f"No AMI test parquet shards under {args.ami_dir}")
    # Same duration limits as the VoxMM manifests.
    filters = yaml.safe_load(
        (PROJECT_ROOT / "configs" / "data.yaml").read_text(encoding="utf-8")
    )["filters"]
    summary = build(
        shards, args.output_dir, filters["min_seconds"], filters["max_seconds"]
    )
    print(json.dumps(summary, indent=2))
    return 0


def build(
    shards: list[Path], output_dir: Path, min_seconds: float, max_seconds: float
) -> dict:
    import pyarrow.parquet as pq
    import soundfile as sf

    clips, rows, total = defaultdict(list), [], 0
    used = defaultdict(int)  # samples already placed in each meeting's WAV
    for shard in shards:
        for batch in pq.ParquetFile(shard).iter_batches(
            batch_size=256, columns=["meeting_id", "audio_id", "text", "audio"]
        ):
            for r in batch.to_pylist():
                total += 1
                audio, rate = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
                if rate != RATE or audio.ndim != 1:
                    raise ValueError(f"{r['audio_id']}: expected mono {RATE} Hz")
                if not min_seconds <= len(audio) / RATE <= max_seconds:
                    continue
                if not r["text"].strip():
                    continue
                meeting, start = r["meeting_id"], used[r["meeting_id"]]
                clips[meeting].append(audio)
                used[meeting] += len(audio)
                rows.append(
                    {
                        "id": r["audio_id"],
                        "video_id": meeting,
                        "split": "ami_ihm_test",
                        "domain": "Meeting",
                        # Half a sample of slack: the loader truncates start * rate.
                        "start": (start + 0.5) / RATE,
                        "end": (used[meeting] + 0.5) / RATE,
                        "text": r["text"],
                        "verbatim_ref": r["text"],
                    }
                )
    (output_dir / "wav").mkdir(parents=True, exist_ok=True)
    for meeting, parts in clips.items():
        # AMI stores float samples; keep them as they are.
        path = output_dir / "wav" / f"{meeting}.wav"
        sf.write(path, np.concatenate(parts), RATE, subtype="FLOAT")
    with (output_dir / "ihm_test.jsonl").open(
        "w", encoding="utf-8", newline="\n"
    ) as out:
        out.writelines(json.dumps(r) + "\n" for r in rows)
    return {
        "segments_all": total,
        "segments": len(rows),
        "meetings": len(clips),
        "hours": round(sum(used.values()) / RATE / 3600, 2),
    }


if __name__ == "__main__":
    raise SystemExit(main())
