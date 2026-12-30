"""Text normalization for the scorer.

- ``whisper_english_normalize``: Whisper's EnglishTextNormalizer as released.
  It deletes ``uh|um|hmm|mm|mhm|mmm``; this is the blind spot behind H2.
- ``verbatim_normalize``: the same normalizer with filler deletion and the
  ``mhm -> hmm`` spelling entry disabled, plus filler canonicalization from
  ``configs/scorer.yaml``. Used for verbatim WER and filler metrics.
- ``content_normalize``: ``verbatim_normalize`` followed by Whisper's filler
  deletion. Used for content WER only.

References and hypotheses go through the same functions.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml
from whisper_normalizer.english import EnglishTextNormalizer

SCORER_CONFIG = Path(__file__).resolve().parents[3] / "configs" / "scorer.yaml"
_NEVER_MATCHES = r"(?!x)x"


@dataclass(frozen=True)
class ScorerConfig:
    schema_version: int
    spelling_to_type: dict[str, str]
    hyphenated: dict[str, str]
    filler_matching: str

    @property
    def filler_types(self) -> frozenset[str]:
        return frozenset(self.spelling_to_type.values())


def parse_scorer_config(raw: dict) -> ScorerConfig:
    canonical = raw["lexicon"]["canonical"]
    spelling_to_type: dict[str, str] = {}
    for filler_type, spellings in canonical.items():
        for spelling in [filler_type, *spellings]:
            previous = spelling_to_type.setdefault(spelling.lower(), filler_type)
            if previous != filler_type:
                raise ValueError(f"spelling {spelling!r} maps to two filler types")
    deleted = set(raw["whisper_normalizer_fillers"])
    missing = set(canonical) - deleted
    if missing:
        raise ValueError(f"filler types not deleted by Whisper's normalizer: {missing}")
    matching = raw.get("filler_matching", "count")
    if matching not in {"count", "alignment"}:
        raise ValueError(f"unknown filler_matching: {matching!r}")
    return ScorerConfig(
        schema_version=int(raw["schema_version"]),
        spelling_to_type=spelling_to_type,
        hyphenated={
            k.lower(): v for k, v in raw["lexicon"].get("hyphenated", {}).items()
        },
        filler_matching=matching,
    )


@lru_cache(maxsize=4)
def load_scorer_config(path: Path = SCORER_CONFIG) -> ScorerConfig:
    return parse_scorer_config(yaml.safe_load(Path(path).read_text(encoding="utf-8")))


@lru_cache(maxsize=1)
def _content_normalizer() -> EnglishTextNormalizer:
    return EnglishTextNormalizer()


@lru_cache(maxsize=1)
def _verbatim_normalizer() -> EnglishTextNormalizer:
    normalizer = EnglishTextNormalizer()
    normalizer.ignore_patterns = _NEVER_MATCHES  # keep fillers
    # Whisper's spelling map rewrites mhm -> hmm, which would merge two types.
    normalizer.standardize_spellings.mapping = {
        k: v for k, v in normalizer.standardize_spellings.mapping.items() if k != "mhm"
    }
    return normalizer


def whisper_english_normalize(text: str) -> str:
    """Whisper's EnglishTextNormalizer, unchanged (deletes fillers)."""
    return " ".join(_content_normalizer()(text).split())


def _join_hyphenated(text: str, hyphenated: dict[str, str]) -> str:
    for form, token in hyphenated.items():
        text = re.sub(
            rf"(?<![\w-]){re.escape(form)}(?![\w-])",
            f" {token} ",
            text,
            flags=re.IGNORECASE,
        )
    return text


def verbatim_normalize(text: str, config: ScorerConfig | None = None) -> str:
    config = config or load_scorer_config()
    tokens = _verbatim_normalizer()(_join_hyphenated(text, config.hyphenated)).split()
    return " ".join(config.spelling_to_type.get(token, token) for token in tokens)


def content_normalize(text: str, config: ScorerConfig | None = None) -> str:
    return whisper_english_normalize(verbatim_normalize(text, config))
