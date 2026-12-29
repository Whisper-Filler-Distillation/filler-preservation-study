"""Pseudo-label filters: standard normalized WER and the filler-aware dual filter.

VoxMM spells most fillers ``uhh``/``umm``, which Whisper's released normalizer does
not delete. The standard filter therefore uses the scorer's content normalization
(canonical spelling, then Whisper's normalizer), as it would behave on a corpus that
writes ``uh``/``um``. ``released_wer`` keeps the raw-spelling variant for the audit.
"""

from __future__ import annotations

import hashlib

from whisper_filler_distill.eval.normalizer import whisper_english_normalize
from whisper_filler_distill.eval.scorer import score_transcripts, wer


def pair_scores(reference: str, hypothesis: str) -> dict:
    """Filter criteria for one (verbatim reference, pseudo-label) pair."""
    score = score_transcripts(reference, hypothesis)
    return {
        "normalized_wer": score.content_wer,
        "released_wer": wer(
            whisper_english_normalize(reference), whisper_english_normalize(hypothesis)
        ),
        "verbatim_wer": score.verbatim_wer,
        "filler_errors": score.filler_insertions
        + score.filler_deletions
        + score.filler_substitutions,
        "reference_fillers": score.reference_fillers,
        "hypothesis_fillers": score.hypothesis_fillers,
        "filler_matches": score.filler_matches,
        "reference_words": score.verbatim_ref_words,
    }


def keeps(scores: dict, data_config: dict) -> bool:
    """Apply the filter described by the ``data`` block of a run config."""
    kind = data_config["filter"]
    if kind == "none":
        return True
    if kind not in {"normalized_wer", "dual"}:
        raise ValueError(f"unknown filter: {kind!r}")
    if scores["normalized_wer"] > _threshold(data_config, "normalized_wer_threshold"):
        return False
    if kind == "normalized_wer":
        return True
    criterion = data_config["filler_criterion"]
    if criterion not in {"filler_errors", "verbatim_wer"}:
        raise ValueError(f"unknown filler_criterion: {criterion!r}")
    return scores[criterion] <= _threshold(data_config, "filler_threshold")


def _threshold(data_config: dict, key: str) -> float:
    value = data_config.get(key)
    if value is None:
        raise ValueError(f"{key} is not set in the run config")
    return value


def ids_sha256(ids: list[str]) -> str:
    """Order-independent hash of a retained-example list."""
    return hashlib.sha256("\n".join(sorted(ids)).encode("utf-8")).hexdigest()
