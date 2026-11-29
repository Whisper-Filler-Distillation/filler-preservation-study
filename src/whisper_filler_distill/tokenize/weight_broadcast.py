"""Broadcast whole-word filler weights across BPE pieces."""

from __future__ import annotations


def broadcast_word_weight(n_pieces: int, word_weight: float = 1.0) -> list[float]:
    if n_pieces < 1:
        raise ValueError("n_pieces must be >= 1")
    piece = word_weight / n_pieces
    return [piece] * n_pieces
