from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from whisper_filler_distill.data.references import build_reference_pair
from whisper_filler_distill.data.splits import (
    UtteranceLevelSplitError,
    VideoStats,
    refuse_utterance_level_split,
    stratified_video_split,
)
from whisper_filler_distill.eval.normalizer import (
    load_scorer_config,
    whisper_english_normalize,
)
from whisper_filler_distill.eval.scorer import score_transcripts

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DROP = PROJECT_ROOT / "data" / "raw" / "large-dataset"


def test_whisper_normalizer_deletes_fillers_but_scorer_keeps_them() -> None:
    spoken = "I uh need um help hmm now"
    normalized = whisper_english_normalize(spoken)
    assert "uh" not in normalized.split()
    assert "um" not in normalized.split()
    assert "hmm" not in normalized.split()
    assert normalized == "i need help now"

    score = score_transcripts(spoken, "I need help now")
    assert score.content_wer == 0.0
    assert score.filler_recall == 0.0
    assert score.filler_deletions == 3


def test_reference_pair_strips_delimiters_and_keeps_spoken_words() -> None:
    pair = build_reference_pair("{uhh} I have (2/two) ideas <prov>")
    assert pair.verbatim_ref == "uhh I have two ideas prov"
    assert "uhh" in pair.spoken_fillers
    assert "uhh" not in pair.content_ref.split()


def test_refuse_utterance_level_split() -> None:
    with pytest.raises(UtteranceLevelSplitError):
        refuse_utterance_level_split("utterance")


def test_stratified_video_split_has_no_overlap() -> None:
    videos = [
        VideoStats("a", "News", 0.01, 10, 10.0),
        VideoStats("b", "News", 0.20, 10, 10.0),
        VideoStats("c", "News", 0.40, 10, 10.0),
        VideoStats("d", "Sports", 0.02, 10, 10.0),
        VideoStats("e", "Sports", 0.22, 10, 10.0),
        VideoStats("f", "Sports", 0.50, 10, 10.0),
    ]
    train, validation = stratified_video_split(videos, seed=640, validation_fraction=0.34)
    assert set(train).isdisjoint(validation)
    assert set(train) | set(validation) == {video.video_id for video in videos}


@pytest.mark.skipif(not (DROP / "vmm_split.zip").is_file(), reason="VoxMM drop absent")
def test_real_dev_split_manifest_unit_is_video() -> None:
    from whisper_filler_distill.data.splits import load_dev_video_stats

    videos = load_dev_video_stats(DROP)
    train, validation = stratified_video_split(videos, seed=640, validation_fraction=0.1)
    assert set(train).isdisjoint(validation)
    assert len(train) + len(validation) == 247


def test_broadcast_word_weight_splits_evenly() -> None:
    from whisper_filler_distill.tokenize.weight_broadcast import broadcast_word_weight

    assert broadcast_word_weight(1, 2.0) == [2.0]
    assert broadcast_word_weight(4, 1.0) == [0.25, 0.25, 0.25, 0.25]


def test_speaker_groups_and_error_types() -> None:
    spec = importlib.util.spec_from_file_location(
        "breakdown", PROJECT_ROOT / "scripts" / "09_speaker_error_breakdown.py"
    )
    breakdown = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(breakdown)
    config = load_scorer_config()

    cuts = breakdown.terciles({"a": (0, 100), "b": (2, 100), "c": (9, 100)})
    assert cuts == (0.0, 0.02)
    assert [breakdown.group_of(f, 100, cuts) for f in (0, 1, 2, 3)] == [
        "low",
        "middle",
        "middle",
        "high",
    ]
    errors = breakdown.error_types(
        "uh so we um went there er today", "uh so we went there um today uh", config
    )
    assert errors == {"kept": 1, "deleted": 1, "other_filler": 1, "inserted": 1}
    assert breakdown.error_types("um yes", "and uh", config) == {
        "became_word": 1,
        "replaced_word": 1,
    }
