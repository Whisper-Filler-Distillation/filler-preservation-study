"""Student init: frozen teacher encoder + maximally spaced decoder layers."""

from __future__ import annotations

import copy


def maximally_spaced_layers(teacher_layers: int, student_layers: int) -> list[int]:
    """Teacher decoder layer ids kept by the student.

    Same rule as distil-whisper's create_student_model.py:
    np.linspace(n - 1, 0, k, dtype=int)[::-1]  (12 -> 4 gives 0, 3, 7, 11).
    """
    if not 1 <= student_layers <= teacher_layers:
        raise ValueError("need 1 <= student_layers <= teacher_layers")
    if student_layers == 1:
        return [teacher_layers - 1]
    step = (teacher_layers - 1) / (student_layers - 1)
    return sorted(int((teacher_layers - 1) - i * step) for i in range(student_layers))


def init_student(teacher, student_layers: int):
    """Copy a WhisperForConditionalGeneration teacher and shrink its decoder.

    The encoder is frozen; the decoder keeps embeddings, final layer norm and
    the selected layers with their teacher weights.
    """
    import torch

    keep = maximally_spaced_layers(teacher.config.decoder_layers, student_layers)
    student = copy.deepcopy(teacher)
    decoder = student.model.decoder
    decoder.layers = torch.nn.ModuleList(decoder.layers[i] for i in keep)
    for new_idx, layer in enumerate(decoder.layers):
        # KV-cache indexing uses layer_idx; renumber after dropping layers.
        if hasattr(layer.self_attn, "layer_idx"):
            layer.self_attn.layer_idx = new_idx
        if hasattr(layer.encoder_attn, "layer_idx"):
            layer.encoder_attn.layer_idx = new_idx
    student.config.decoder_layers = student_layers
    student.config.teacher_decoder_layer_ids = keep
    for param in student.model.encoder.parameters():
        param.requires_grad = False
    return student
