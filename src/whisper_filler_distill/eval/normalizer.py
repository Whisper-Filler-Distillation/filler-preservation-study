"""Whisper-like English normalizer used only for content WER checks.

This intentionally focuses on the documented filler-deletion blind spot and a
small set of text cleanups. It is not a full reimplementation of every Whisper
normalization rule.
"""

from __future__ import annotations

import re

WHISPER_FILLERS = ("uh", "um", "hmm", "mm", "mhm", "mmm")


def whisper_english_normalize(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^\w\s'-]", " ", text)
    tokens = []
    for token in text.split():
        if token in WHISPER_FILLERS:
            continue
        tokens.append(token)
    return " ".join(tokens)
