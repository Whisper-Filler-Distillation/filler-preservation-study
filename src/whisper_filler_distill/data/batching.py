"""Turn manifest rows into Whisper training batches."""

from __future__ import annotations

from pathlib import Path

from whisper_filler_distill.data.manifest import load_segment_audio
from whisper_filler_distill.tokenize.weight_broadcast import filler_token_weights


def label_ids(
    tokenizer, text: str, decoder_start_id: int, max_tokens: int
) -> list[int]:
    """Token ids for a target text, without the decoder start token.

    The model prepends decoder_start_token_id itself when it shifts labels.
    """
    ids = tokenizer(text).input_ids
    if ids and ids[0] == decoder_start_id:
        ids = ids[1:]
    return ids[:max_tokens]


class SegmentCollator:
    def __init__(
        self,
        processor,
        audio_dir: Path,
        label_field: str,
        max_tokens: int,
        decoder_start_id: int,
        sample_rate: int = 16000,
        filler_beta: float | None = None,
    ):
        self.processor = processor
        self.audio_dir = audio_dir
        self.label_field = label_field
        self.max_tokens = max_tokens
        self.decoder_start_id = decoder_start_id
        self.sample_rate = sample_rate
        self.filler_beta = filler_beta

    def __call__(self, rows: list[dict]) -> dict:
        import torch

        audio = [load_segment_audio(self.audio_dir, r, self.sample_rate) for r in rows]
        features = self.processor.feature_extractor(
            audio, sampling_rate=self.sample_rate, return_tensors="pt"
        ).input_features
        labels = [
            label_ids(
                self.processor.tokenizer,
                r[self.label_field],
                self.decoder_start_id,
                self.max_tokens,
            )
            for r in rows
        ]
        width = max(len(x) for x in labels)
        padded = torch.full((len(rows), width), -100, dtype=torch.long)
        for i, ids in enumerate(labels):
            padded[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
        batch = {"input_features": features, "labels": padded}
        if self.filler_beta is not None:
            weights = torch.ones(padded.shape)
            for i, ids in enumerate(labels):
                weights[i, : len(ids)] = torch.tensor(
                    filler_token_weights(
                        self.processor.tokenizer, ids, self.filler_beta
                    )
                )
            batch["token_weights"] = weights
        return batch
