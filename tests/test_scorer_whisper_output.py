"""Scorer behaviour on Whisper-style (cased, punctuated) output. See issue #1.

Each test states the expected behaviour. All of them failed on c0635df.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from whisper_filler_distill.eval.normalizer import (
    load_scorer_config,
    parse_scorer_config,
    verbatim_normalize,
)
from whisper_filler_distill.eval.scorer import aggregate, score_transcripts

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "scorer.yaml"


# --- 1. Punctuation is not a word --------------------------------------------


def test_punctuation_is_not_a_word_error() -> None:
    s = score_transcripts("i have ideas", "I have ideas.")
    assert s.verbatim_wer == 0.0


def test_punctuated_filler_output_matches_reference() -> None:
    s = score_transcripts("uh i mean um okay", "Uh, I mean, um... okay.")
    assert s.verbatim_wer == 0.0


def test_hyphenated_word_matches_spaced_form() -> None:
    # Whisper's normalizer turns hyphens into spaces; ours should agree.
    s = score_transcripts("a well known fact", "A well-known fact.")
    assert s.verbatim_wer == 0.0


# --- 2. Filler spellings are canonicalized -----------------------------------


def test_mm_hmm_is_one_mhm() -> None:
    s = score_transcripts("mhm sure", "Mm-hmm. Sure.")
    assert s.hypothesis_fillers == 1
    assert s.filler_recall == 1.0
    assert s.content_wer == 0.0


@pytest.mark.parametrize(
    "ref, hyp",
    [("umm okay", "Um, okay."), ("uhh okay", "Uh, okay."), ("erm okay", "Um, okay.")],
)
def test_voxmm_spelling_matches_whisper_spelling(ref: str, hyp: str) -> None:
    s = score_transcripts(ref, hyp)
    assert s.filler_recall == 1.0
    assert s.filler_substitutions == 0


def test_content_wer_ignores_voxmm_filler_spellings() -> None:
    s = score_transcripts("erm i think umm yes", "I think yes.")
    assert s.content_wer == 0.0


def test_uh_huh_is_not_a_filler() -> None:
    # Without joining, "uh-huh" splits into "uh huh" and "uh" counts as a filler.
    s = score_transcripts("uh-huh sure", "Uh-huh, sure.")
    assert s.reference_fillers == 0
    assert s.verbatim_wer == 0.0


def test_mhm_is_not_rewritten_to_hmm_in_verbatim() -> None:
    # Whisper's spelling map has mhm -> hmm; that would merge two filler types.
    assert verbatim_normalize("Mhm, hmm.") == "mhm hmm"


# --- 3. Content WER uses Whisper's normalizer --------------------------------


def test_content_wer_number_written_vs_spoken() -> None:
    s = score_transcripts("i have two ideas", "I have 2 ideas.")
    assert s.content_wer == 0.0


def test_content_wer_contraction_spelling() -> None:
    s = score_transcripts("we are going to win", "We're gonna win.")
    assert s.content_wer == 0.0


# --- 4. Configuration is the source of truth ---------------------------------


def test_scorer_uses_lexicon_from_config() -> None:
    raw = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    config = load_scorer_config()
    for filler_type, spellings in raw["lexicon"]["canonical"].items():
        for spelling in spellings:
            assert config.spelling_to_type[spelling] == filler_type


def test_changing_config_changes_scores() -> None:
    raw = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    raw["lexicon"]["canonical"]["um"] = ["um", "umm"]  # drop erm
    config = parse_scorer_config(raw)
    s = score_transcripts("erm okay", "Um, okay.", config=config)
    assert s.reference_fillers == 0  # erm is now an ordinary word


def test_config_rejects_type_not_deleted_by_whisper() -> None:
    raw = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    raw["lexicon"]["canonical"]["ah"] = ["ah", "ahh"]
    with pytest.raises(ValueError):
        parse_scorer_config(raw)


# --- 5. Undefined metrics and corpus aggregation ------------------------------


def test_no_fillers_anywhere_is_undefined_not_zero() -> None:
    s = score_transcripts("i have ideas", "I have ideas.")
    assert s.filler_precision is None
    assert s.filler_recall is None
    assert s.filler_f1 is None


def test_aggregate_is_micro_average() -> None:
    scores = [
        score_transcripts("uh i um think so", "I think so."),  # 2 ref fillers, 0 found
        score_transcripts("i have ideas", "I have ideas."),  # no fillers
        score_transcripts("um yes", "Um, yes."),  # 1 of 1 found
    ]
    corpus = aggregate(scores)
    assert corpus["filler_recall"] == pytest.approx(1 / 3)
    assert corpus["filler_precision"] == 1.0
    # verbatim: 2 errors over 5 + 3 + 2 = 10 reference words
    assert corpus["verbatim_wer"] == pytest.approx(2 / 10)
    assert corpus["content_wer"] == 0.0


# --- 6. Alignment-based matching (optional, filler_matching: alignment) -------


def test_alignment_matching_uses_position() -> None:
    raw = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    raw["filler_matching"] = "count"
    count_config = parse_scorer_config(raw)
    ref, hyp = "uh i went home um", "Um, I went home."
    by_count = score_transcripts(ref, hyp, config=count_config)
    by_alignment = score_transcripts(ref, hyp)
    assert by_count.filler_matches == 1  # count ignores position
    assert by_alignment.filler_matches == 0
    assert by_alignment.filler_substitutions == 1  # uh -> um at the same position
    assert by_alignment.filler_deletions == 1  # trailing um missing
