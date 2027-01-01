"""Decoding shared by evaluation and pseudo-label caching."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from whisper_filler_distill.data.manifest import load_segment_audio


def load_whisper(name: str):
    """Return (model, processor) on the GPU in fp16, or on the CPU in fp32."""
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    processor = WhisperProcessor.from_pretrained(name)
    model = WhisperForConditionalGeneration.from_pretrained(name, torch_dtype=dtype)
    return model.to(device).eval(), processor


def greedy_decode(
    model,
    processor,
    rows: list[dict],
    audio_dir: Path,
    batch_size: int,
    *,
    num_beams: int = 1,
    prompt: str | None = None,
) -> Iterator[list[tuple[dict, str]]]:
    """Yield one list of (row, transcript) per batch.

    The defaults are greedy without a prompt; the other settings are only for the
    decoding control.
    """
    import torch

    options = {"num_beams": num_beams, "do_sample": False, "max_new_tokens": 440}
    if prompt:
        ids = processor.get_prompt_ids(prompt, return_tensors="pt")
        options["prompt_ids"] = ids.to(model.device)
        options["max_new_tokens"] -= len(ids)  # prompt and output share 448 positions
    for i in range(0, len(rows), batch_size):
        chunk = rows[i : i + batch_size]
        audio = [load_segment_audio(audio_dir, r) for r in chunk]
        features = processor.feature_extractor(
            audio, sampling_rate=16000, return_tensors="pt"
        ).input_features.to(model.device, model.dtype)
        with torch.no_grad():
            ids = model.generate(features, **options)
        hyps = processor.batch_decode(ids, skip_special_tokens=True)
        yield [(r, h.strip()) for r, h in zip(chunk, hyps, strict=True)]
