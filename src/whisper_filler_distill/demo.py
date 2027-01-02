"""Teacher-versus-student comparison of one audio file (scripts/08_demo.py)."""

from __future__ import annotations

import subprocess
import time
from pathlib import Path

import numpy as np

from whisper_filler_distill.eval.normalizer import (
    load_scorer_config,
    verbatim_normalize,
)
from whisper_filler_distill.eval.scorer import score_transcripts

RATE = 16000
MAX_SECONDS = 30  # one Whisper window, as in training and evaluation


def read_audio(path: str | Path) -> np.ndarray:
    """Any file ffmpeg can read, as mono 16 kHz float32."""
    command = ["ffmpeg", "-v", "error", "-nostdin", "-i", str(path)]
    command += ["-f", "f32le", "-ac", "1", "-ar", str(RATE), "-"]
    done = subprocess.run(command, capture_output=True)
    if done.returncode:
        raise ValueError(f"cannot read {path}: {done.stderr.decode(errors='replace')}")
    audio = np.frombuffer(done.stdout, dtype=np.float32)
    if not 0.1 <= len(audio) / RATE <= MAX_SECONDS:
        raise ValueError(
            f"audio is {len(audio) / RATE:.1f} s; use a clip of up to {MAX_SECONDS} s"
        )
    return audio


def model_size_mb(name: str, model) -> float:
    """Size of the weight file; parameter bytes for a model from the Hub."""
    weights = Path(name) / "model.safetensors"
    if weights.is_file():
        return weights.stat().st_size / 1e6
    return sum(p.numel() * p.element_size() for p in model.parameters()) / 1e6


def transcribe(model, processor, audio: np.ndarray) -> tuple[str, float]:
    """Greedy transcript and seconds, with the decoding settings of 06_eval.py."""
    import torch

    start = time.perf_counter()
    features = processor.feature_extractor(
        [audio], sampling_rate=RATE, return_tensors="pt"
    ).input_features.to(model.device, model.dtype)
    with torch.no_grad():
        ids = model.generate(features, num_beams=1, do_sample=False, max_new_tokens=440)
    text = processor.batch_decode(ids, skip_special_tokens=True)[0].strip()
    return text, time.perf_counter() - start


def mark_fillers(text: str) -> list[tuple[str, str | None]]:
    """(word, "filler" or None) for every written word, in order."""
    config = load_scorer_config()
    out = []
    for word in text.split():
        tokens = verbatim_normalize(word, config).split()
        filler = any(t in config.filler_types for t in tokens)
        out.append((word + " ", "filler" if filler else None))
    return out


def compare(models: dict, audio: np.ndarray, reference: str = "") -> dict:
    """Run every model on the clip; scores need a verbatim reference.

    ``models`` maps a label to (model, processor, size in MB).
    """
    out = {}
    for label, (model, processor, size_mb) in models.items():
        text, seconds = transcribe(model, processor, audio)
        row = {
            "transcript": text,
            "fillers": sum(tag is not None for _, tag in mark_fillers(text)),
            "latency_s": seconds,
            "real_time_factor": seconds / (len(audio) / RATE),
            "size_mb": size_mb,
        }
        if reference.strip():
            score = score_transcripts(reference, text)
            row |= {
                "content_wer": score.content_wer,
                "verbatim_wer": score.verbatim_wer,
                "filler_f1": score.filler_f1,
            }
        out[label] = row
    return out
