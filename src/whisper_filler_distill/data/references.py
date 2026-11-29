"""Build content and verbatim references from VoxMM-style markup."""

from __future__ import annotations

import re
from dataclasses import dataclass

CURLY_RE = re.compile(r"\{([^{}]+)\}")
ANGLE_RE = re.compile(r"<([^<>]+)>")
ABBREV_RE = re.compile(r"!([^!]+)!")
NUMERIC_RE = re.compile(r"\(([^()/]+)/([^()]+)\)")
PAREN_MISC_RE = re.compile(r"\(([^()]+)\)")
WHITESPACE_RE = re.compile(r"\s+")

DEFAULT_FILLERS = {
    "uh",
    "uhh",
    "um",
    "umm",
    "hmm",
    "mhm",
    "mm",
    "mmm",
    "erm",
    "er",
}


@dataclass(frozen=True)
class ReferencePair:
    verbatim_ref: str
    content_ref: str
    spoken_fillers: tuple[str, ...]


def _normalize_spaces(text: str) -> str:
    return WHITESPACE_RE.sub(" ", text).strip()


def strip_markup_keep_spoken(text: str) -> str:
    """Strip annotation delimiters while keeping spoken lexical material."""
    text = CURLY_RE.sub(r"\1", text)
    text = ANGLE_RE.sub(r"\1", text)
    text = ABBREV_RE.sub(r"\1", text)
    text = NUMERIC_RE.sub(r"\2", text)  # keep spoken form
    text = PAREN_MISC_RE.sub(r"\1", text)
    return _normalize_spaces(text)


def remove_fillers(text: str, fillers: set[str] | None = None) -> str:
    fillers = {item.lower() for item in (fillers or DEFAULT_FILLERS)}
    tokens = []
    for token in text.split():
        cleaned = re.sub(r"^[^A-Za-z0-9']+|[^A-Za-z0-9']+$", "", token)
        if cleaned.lower() in fillers:
            continue
        tokens.append(token)
    return _normalize_spaces(" ".join(tokens))


def build_reference_pair(
    text: str, fillers: set[str] | None = None
) -> ReferencePair:
    fillers = {item.lower() for item in (fillers or DEFAULT_FILLERS)}
    verbatim = strip_markup_keep_spoken(text)
    spoken = tuple(
        token.lower()
        for token in re.findall(r"[A-Za-z]+(?:-[A-Za-z]+)?", verbatim)
        if token.lower() in fillers
    )
    content = remove_fillers(verbatim, fillers)
    return ReferencePair(
        verbatim_ref=verbatim, content_ref=content, spoken_fillers=spoken
    )
