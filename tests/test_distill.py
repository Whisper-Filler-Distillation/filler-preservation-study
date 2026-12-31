import numpy as np
import pytest

from whisper_filler_distill.distill.filters import ids_sha256, keeps, pair_scores
from whisper_filler_distill.eval.bootstrap import cluster_counts, paired_comparison
from whisper_filler_distill.eval.scorer import aggregate, score_transcripts

STANDARD = {"filter": "normalized_wer", "normalized_wer_threshold": 0.1}
DUAL = {
    **STANDARD,
    "filter": "dual",
    "filler_criterion": "filler_errors",
    "filler_threshold": 0,
}


def test_standard_filter_is_blind_to_dropped_fillers_and_dual_is_not():
    dropped = pair_scores("so um I think uh it works", "So I think it works.")
    assert dropped["normalized_wer"] == 0
    assert dropped["filler_errors"] == 2
    assert keeps(dropped, STANDARD)
    assert not keeps(dropped, DUAL)

    exact = pair_scores("so um I think it works", "So, um, I think it works.")
    assert keeps(exact, STANDARD) and keeps(exact, DUAL)

    wrong = pair_scores("so um I think it works", "um completely different words")
    assert not keeps(wrong, STANDARD) and not keeps(wrong, DUAL)


def test_voxmm_filler_spellings_are_canonicalized_before_filtering():
    scores = pair_scores("so umm I think uhh it works", "So I think it works.")
    assert scores["normalized_wer"] == 0
    assert scores["released_wer"] > 0  # the released normalizer keeps uhh/umm
    assert keeps(scores, STANDARD) and not keeps(scores, DUAL)


def test_filter_requires_an_explicit_threshold():
    scores = pair_scores("a b", "a b")
    with pytest.raises(ValueError, match="normalized_wer_threshold"):
        keeps(scores, {"filter": "normalized_wer", "normalized_wer_threshold": None})


def test_ids_hash_ignores_order():
    assert ids_sha256(["a", "b"]) == ids_sha256(["b", "a"]) != ids_sha256(["a"])


def test_bootstrap_matches_aggregate_and_is_paired():
    refs = ["um I see", "uh yes it is", "well um okay", "no fillers here"]
    a = [score_transcripts(r, r) for r in refs]
    b = [score_transcripts(r, r.replace("um ", "")) for r in refs]
    clusters, order = ["v1", "v1", "v2", "v3"], ["v1", "v2", "v3"]
    counts = [cluster_counts(x, clusters, order) for x in (a, b)]
    out = paired_comparison(*counts, resamples=500)
    assert out["filler_recall"]["b"]["value"] == aggregate(b)["filler_recall"]
    assert out["verbatim_wer"]["b"]["value"] == aggregate(b)["verbatim_wer"]
    assert out["content_wer"]["delta_b_minus_a"] == {"value": 0.0, "ci95": (0.0, 0.0)}
    low, high = out["filler_recall"]["delta_b_minus_a"]["ci95"]
    assert low <= out["filler_recall"]["delta_b_minus_a"]["value"] <= high <= 0
    same = paired_comparison(counts[0], counts[0], resamples=100)
    assert np.allclose(same["filler_f1"]["delta_b_minus_a"]["ci95"], 0)


def test_distillation_loss_ignores_padding_and_scales_kl():
    torch = pytest.importorskip("torch")
    from whisper_filler_distill.distill.losses import distillation_loss

    torch.manual_seed(0)
    student, teacher = torch.randn(2, 3, 7), torch.randn(2, 3, 7)
    labels = torch.tensor([[1, 2, -100], [3, -100, -100]])

    def loss(s, t, kl_weight):
        return distillation_loss(
            s, labels, ce_weight=1.0, kl_weight=kl_weight, teacher_logits=t
        )

    total, ce, kl = loss(student, teacher, 0.8)
    assert torch.isclose(total, ce + 0.8 * kl)
    p = (teacher[labels != -100] / 2).softmax(-1)
    q = (student[labels != -100] / 2).softmax(-1)
    assert torch.isclose(kl, 4 * (p * (p / q).log()).sum(-1).mean(), atol=1e-5)
    changed = student.clone()
    changed[labels == -100] = 99.0
    assert torch.isclose(loss(changed, teacher, 0.8)[0], total)
    assert loss(student, student, 0.8)[2].abs() < 1e-6
    assert loss(student, None, 0.0)[2] == 0


def test_token_weights_scale_both_terms_and_one_changes_nothing():
    torch = pytest.importorskip("torch")
    from whisper_filler_distill.distill.losses import distillation_loss

    torch.manual_seed(0)
    student, teacher = torch.randn(1, 3, 7), torch.randn(1, 3, 7)
    labels = torch.tensor([[1, 2, -100]])

    def loss(weights, labels=labels):
        return distillation_loss(
            student,
            labels,
            ce_weight=1.0,
            kl_weight=0.8,
            teacher_logits=teacher,
            token_weights=weights,
        )

    plain = loss(None)
    for a, b in zip(plain, loss(torch.ones(1, 3)), strict=True):
        assert torch.isclose(a, b)
    first = loss(None, torch.tensor([[1, -100, -100]]))
    for all_, one, got in zip(
        plain, first, loss(torch.tensor([[3.0, 1.0, 99.0]])), strict=True
    ):
        assert torch.isclose(got, all_ + 2 * one / 2)  # +2 on one of two tokens


class _Tokenizer:
    all_special_ids = [0]

    def __init__(self, pieces):
        self.pieces = pieces

    def convert_ids_to_tokens(self, ids):
        return [self.pieces[i] for i in ids]

    def convert_tokens_to_string(self, tokens):
        return "".join(tokens).replace("\u0120", " ")


def test_filler_weights_cover_whole_words_only():
    from whisper_filler_distill.tokenize.weight_broadcast import filler_token_weights

    pieces = ["<s>", "u", "hh", "\u0120I", "\u0120um", "\u0120um", "brella"]
    pieces += ["\u0120uh", "-", "huh"]
    ids = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0]
    tok = _Tokenizer(pieces)
    # "uhh" shares its extra weight; "umbrella" and "uh-huh" are not fillers.
    assert filler_token_weights(tok, ids, 4) == [1, 2.5, 2.5, 1, 4, 1, 1, 1, 1, 1, 1]
    assert filler_token_weights(tok, ids, 1) == [1.0] * len(ids)


def test_filler_word_ignores_punctuation():
    from whisper_filler_distill.tokenize.weight_broadcast import is_filler_word

    assert all(is_filler_word(w) for w in ("um...", "Uhh,", "Mm-hmm.", "erm"))
    assert not any(is_filler_word(w) for w in ("uh-huh", "umbrella", "...", "I"))


def _train_script():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "05_train_student.py"
    spec = importlib.util.spec_from_file_location("train_student", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_r5_takes_the_recipe_and_r4_needs_beta():
    resolve_run = _train_script().resolve_run
    r5 = resolve_run("R5", "R3", None)
    assert r5["student"]["decoder_layers"] == 2
    assert r5["loss"]["kl_weight"] == 0.8
    assert r5["data"]["retained_ids_from"] == "R3"
    r5 = resolve_run("R5", "R4", 2)
    assert (r5["loss"]["filler_beta"], r5["data"]["retained_ids_from"]) == (2, "R3")
    assert resolve_run("R5", "R2", None)["data"]["retained_ids_from"] == "R1"
    for bad in (("R5", None, None), ("R4", None, None), ("R4", None, 3)):
        with pytest.raises(SystemExit):
            resolve_run(*bad)
    with pytest.raises(SystemExit):
        resolve_run("R3", None, 2)


def test_b3_is_unfiltered_and_hour_matched_to_r2(tmp_path):
    import json

    module = _train_script()
    rows = [{"id": f"v-{i}", "start": 0.0, "end": 1.0 + i % 3} for i in range(300)]
    kept = [r["id"] for r in rows[:200]]
    (tmp_path / "retained_R1.txt").write_text("\n".join(kept), encoding="utf-8")
    audit = {"filters": {"R1": {"retained_ids_sha256": ids_sha256(kept)}}}
    (tmp_path / "audit.json").write_text(json.dumps(audit), encoding="utf-8")
    labels = tmp_path / "labels.jsonl"
    labels.write_text(
        "".join(json.dumps({"id": r["id"], "pseudo_label": "x"}) + "\n" for r in rows),
        encoding="utf-8",
    )
    run = module.resolve_run("B3", None, None)
    got, field = module.select_rows(rows, run, labels, tmp_path)
    hours = sum(r["end"] - r["start"] for r in got)
    target = sum(r["end"] - r["start"] for r in rows[:200])
    assert field == "pseudo_label" and target <= hours < target + 3
    assert {r["id"] for r in got} - set(kept)  # not just the filtered pool
