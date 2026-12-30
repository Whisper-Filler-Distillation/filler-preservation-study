"""Segment manifests (JSONL rows) and segment audio for training and evaluation."""

from __future__ import annotations

import json
from collections import OrderedDict
from pathlib import Path
from zipfile import ZipFile

from whisper_filler_distill.data.references import strip_markup_keep_spoken


def _official_test_ids(drop: Path) -> set[str]:
    with ZipFile(drop / "vmm_split.zip") as splits:
        return {
            line.strip()
            for line in splits.read("split/test.txt").decode().splitlines()
            if line.strip()
        }


def build_segment_rows(
    drop: Path, video_ids: list[str], split: str, filters: dict
) -> tuple[list[dict], OrderedDict[str, int]]:
    """Return manifest rows and the segment count left after each filter."""
    locked = set(video_ids) & _official_test_ids(drop)
    if locked:
        raise ValueError(f"Official Test videos requested: {sorted(locked)[:5]}")

    patterns = [p.lower() for p in filters.get("drop_text_patterns", [])]
    counts: OrderedDict[str, int] = OrderedDict(
        (k, 0) for k in ("all", "overlap", "text_patterns", "duration", "empty_text")
    )
    rows: list[dict] = []
    with ZipFile(drop / "vmm_metadata.zip") as metadata:
        for video_id in video_ids:
            record = json.loads(metadata.read(f"metadata/{video_id}.json"))
            domain = str(record["video_infos"]["category"]).title()
            for seg in record["segments"]:
                counts["all"] += 1
                if filters.get("drop_overlapped") and seg.get("overlapped_duration", 0):
                    continue
                counts["overlap"] += 1
                if any(p in seg["text"].lower() for p in patterns):
                    continue
                counts["text_patterns"] += 1
                duration = seg["end"] - seg["start"]
                if not filters["min_seconds"] <= duration <= filters["max_seconds"]:
                    continue
                counts["duration"] += 1
                verbatim = strip_markup_keep_spoken(seg["text"])
                if not verbatim:
                    continue
                counts["empty_text"] += 1
                rows.append(
                    {
                        "id": f"{video_id}-{seg['segment_index']}",
                        "video_id": video_id,
                        "split": split,
                        "domain": domain,
                        "start": seg["start"],
                        "end": seg["end"],
                        "text": seg["text"],
                        "verbatim_ref": verbatim,
                    }
                )
    return rows, counts


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_segment_audio(audio_dir: Path, row: dict, sample_rate: int = 16000):
    """Read one segment from its video WAV as mono float32."""
    import soundfile as sf

    path = audio_dir / f"{row['video_id']}.wav"
    rate = sf.info(path).samplerate
    # shortcut: no resampling; fail loudly if a WAV is not 16 kHz.
    if rate != sample_rate:
        raise ValueError(f"{path} is {rate} Hz, expected {sample_rate}")
    audio, _ = sf.read(
        path,
        start=int(row["start"] * rate),
        stop=int(row["end"] * rate),
        dtype="float32",
        always_2d=True,
    )
    return audio.mean(axis=1)
