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
