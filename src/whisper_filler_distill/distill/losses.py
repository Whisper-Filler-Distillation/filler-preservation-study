"""Distil-Whisper objective: pseudo-label CE + weighted, temperature-scaled KL."""

from __future__ import annotations


def distillation_loss(
    student_logits,
    labels,
    *,
    ce_weight: float,
    kl_weight: float = 0.0,
    teacher_logits=None,
    temperature: float = 2.0,
    token_weights=None,
):
    """Return (total, ce, kl), averaged over label tokens (-100 is ignored).

    The KL term is KL(teacher || student) at ``temperature``, times T^2.
    ``token_weights`` (R4) multiplies both terms per token; the sum is still divided
    by the number of label tokens, so weights of 1 change nothing.
    """
    import torch
    import torch.nn.functional as F

    mask = labels != -100
    logits = student_logits[mask].float()
    weights = None if token_weights is None else token_weights[mask]
    if weights is None:
        ce = F.cross_entropy(logits, labels[mask])
    else:
        ce = (F.cross_entropy(logits, labels[mask], reduction="none") * weights).mean()
    kl = torch.zeros((), device=logits.device)
    if kl_weight:
        teacher = F.log_softmax(teacher_logits[mask].float() / temperature, dim=-1)
        student = F.log_softmax(logits / temperature, dim=-1)
        if weights is None:
            kl = F.kl_div(student, teacher, reduction="batchmean", log_target=True)
        else:
            per_token = F.kl_div(student, teacher, reduction="none", log_target=True)
            kl = (per_token.sum(-1) * weights).mean()
        kl = kl * temperature**2
    return ce_weight * ce + kl_weight * kl, ce, kl
