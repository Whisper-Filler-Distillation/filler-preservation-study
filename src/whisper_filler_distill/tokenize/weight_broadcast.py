"""Broadcast whole-word filler weights across BPE pieces."""

from __future__ import annotations

from functools import lru_cache
from string import punctuation

from whisper_filler_distill.eval.normalizer import (
    load_scorer_config,
    verbatim_normalize,
)


def broadcast_word_weight(n_pieces: int, word_weight: float = 1.0) -> list[float]:
    if n_pieces < 1:
        raise ValueError("n_pieces must be >= 1")
    piece = word_weight / n_pieces
    return [piece] * n_pieces


@lru_cache(maxsize=100_000)
def is_filler_word(word: str) -> bool:
    """True if every token of the word is a filler in the frozen lexicon."""
    # A trailing "..." would otherwise survive normalization as a "." token.
    tokens = verbatim_normalize(word.strip(punctuation + "…")).split()
    return bool(tokens) and set(tokens) <= load_scorer_config().filler_types


def filler_token_weights(tokenizer, ids: list[int], beta: float) -> list[float]:
    """Loss weight per label token (R4).

    Tokens outside fillers weigh 1. A filler word adds beta - 1 in total, spread over
    its BPE pieces, so long spellings are not over-weighted and beta = 1 is R3.
    """
    if beta < 1:
        raise ValueError("beta must be >= 1")
    special = set(tokenizer.all_special_ids)
    pieces = tokenizer.convert_ids_to_tokens(ids)
    words: list[list[int]] = []
    in_word = False
    for i, (token_id, piece) in enumerate(zip(ids, pieces, strict=True)):
        if token_id in special:
            in_word = False
            continue
        if in_word and not piece.startswith("\u0120"):  # GPT-2 BPE word-start marker
            words[-1].append(i)
        else:
            words.append([i])
        in_word = True
    weights = [1.0] * len(ids)
    for word in words:
        text = tokenizer.convert_tokens_to_string([pieces[i] for i in word])
        if is_filler_word(text.strip()):
            extra = broadcast_word_weight(len(word), beta - 1)
            for i, value in zip(word, extra, strict=True):
                weights[i] += value
    return weights
