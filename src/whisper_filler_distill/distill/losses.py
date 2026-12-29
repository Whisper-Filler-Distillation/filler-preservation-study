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
):
    """Return (total, ce, kl), averaged over label tokens (-100 is ignored).

    The KL term is KL(teacher || student) at ``temperature``, times T^2.
    """
    import torch
    import torch.nn.functional as F

    mask = labels != -100
    logits = student_logits[mask].float()
    ce = F.cross_entropy(logits, labels[mask])
    kl = torch.zeros((), device=logits.device)
    if kl_weight:
        teacher = F.log_softmax(teacher_logits[mask].float() / temperature, dim=-1)
        student = F.log_softmax(logits / temperature, dim=-1)
        kl = (
            F.kl_div(student, teacher, reduction="batchmean", log_target=True)
            * temperature**2
        )
    return ce_weight * ce + kl_weight * kl, ce, kl
