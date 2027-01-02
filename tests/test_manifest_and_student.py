import json
from zipfile import ZipFile

import pytest

from whisper_filler_distill.data.manifest import build_segment_rows
from whisper_filler_distill.models.student import maximally_spaced_layers

FILTERS = {
    "drop_overlapped": True,
    "drop_text_patterns": ["(inaudible)"],
    "min_seconds": 0.5,
    "max_seconds": 30.0,
}


def _drop(tmp_path, segments, test_ids=("t1",)):
    with ZipFile(tmp_path / "vmm_split.zip", "w") as z:
        z.writestr("split/test.txt", "\n".join(test_ids))
    with ZipFile(tmp_path / "vmm_metadata.zip", "w") as z:
        z.writestr(
            "metadata/v1.json",
            json.dumps({"video_infos": {"category": "news"}, "segments": segments}),
        )
    return tmp_path


def _seg(i, text, start=0.0, end=2.0, overlap=0):
    return {
        "segment_index": i,
        "start": start,
        "end": end,
        "text": text,
        "overlapped_duration": overlap,
    }


def test_manifest_filters_and_keeps_fillers(tmp_path):
    drop = _drop(
        tmp_path,
        [
            _seg(0, "so {um} I think <wh> it works"),
            _seg(1, "overlapping speech", overlap=0.4),
            _seg(2, "something (inaudible) here"),
            _seg(3, "too short", end=0.2),
        ],
    )
    rows, counts = build_segment_rows(drop, ["v1"], "train", FILTERS)
    assert [r["id"] for r in rows] == ["v1-0"]
    assert rows[0]["verbatim_ref"] == "so um I think wh it works"
    assert rows[0]["domain"] == "News"
    assert list(counts.values()) == [4, 3, 2, 1, 1]


def test_manifest_refuses_official_test(tmp_path):
    drop = _drop(tmp_path, [], test_ids=("v1",))
    with pytest.raises(ValueError, match="Official Test"):
        build_segment_rows(drop, ["v1"], "train", FILTERS)


@pytest.mark.parametrize(
    ("teacher", "student", "expected"),
    [(12, 4, [0, 3, 7, 11]), (12, 2, [0, 11]), (4, 4, [0, 1, 2, 3]), (12, 1, [11])],
)
def test_maximally_spaced_layers(teacher, student, expected):
    assert maximally_spaced_layers(teacher, student) == expected


def _tiny_whisper():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    config = transformers.WhisperConfig(
        vocab_size=100,
        d_model=16,
        encoder_layers=2,
        decoder_layers=6,
        encoder_attention_heads=2,
        decoder_attention_heads=2,
        encoder_ffn_dim=32,
        decoder_ffn_dim=32,
        num_mel_bins=8,
        max_source_positions=10,
        max_target_positions=20,
        decoder_start_token_id=1,
        pad_token_id=0,
        eos_token_id=2,
        bos_token_id=1,
    )
    return torch, transformers.WhisperForConditionalGeneration(config).eval()


def test_init_student_copies_spaced_layers_and_freezes_encoder():
    from whisper_filler_distill.models.student import init_student

    torch, teacher = _tiny_whisper()
    student = init_student(teacher, 2)
    assert student.config.decoder_layers == 2
    assert student.config.teacher_decoder_layer_ids == [0, 5]
    t_layers, s_layers = teacher.model.decoder.layers, student.model.decoder.layers
    for s_idx, t_idx in enumerate([0, 5]):
        assert torch.equal(s_layers[s_idx].fc1.weight, t_layers[t_idx].fc1.weight)
    assert not any(p.requires_grad for p in student.model.encoder.parameters())
    assert all(p.requires_grad for p in student.model.decoder.parameters())
    assert len(teacher.model.decoder.layers) == 6  # teacher untouched

    features = torch.randn(1, 8, 20)
    labels = torch.tensor([[5, 6, 2]])
    assert torch.isfinite(student(input_features=features, labels=labels).loss)
    out = student.generate(features, max_new_tokens=3, do_sample=False)
    assert out.shape[0] == 1


def test_label_ids_drop_decoder_start():
    from whisper_filler_distill.data.batching import label_ids

    class Tok:
        def __call__(self, text):
            return type("E", (), {"input_ids": [1, 7, 8, 9, 2]})()

    assert label_ids(Tok(), "x", decoder_start_id=1, max_tokens=10) == [7, 8, 9, 2]
    assert label_ids(Tok(), "x", decoder_start_id=1, max_tokens=2) == [7, 8]


def test_ami_manifest_keeps_each_clip(tmp_path):
    import importlib.util
    import io
    from pathlib import Path

    import numpy as np
    import pytest

    from whisper_filler_distill.data.manifest import load_segment_audio, read_jsonl

    sf = pytest.importorskip("soundfile")
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    script = Path(__file__).parents[1] / "scripts" / "01c_build_ami_manifest.py"
    spec = importlib.util.spec_from_file_location("ami_manifest", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    def clip(value, samples):
        buffer = io.BytesIO()
        audio = np.full(samples, value, "float32")  # AMI clips are float WAVs
        sf.write(buffer, audio, 16000, format="WAV", subtype="FLOAT")
        return {"bytes": buffer.getvalue(), "path": None}

    rows = [  # the 0.1 s clip and the empty text are dropped
        ("m1", "a", "UM YES", clip(0.125, 16001)),
        ("m2", "b", "NO", clip(0.25, 8000)),
        ("m1", "c", "SHORT", clip(0.5, 1600)),
        ("m1", "d", "MM-HMM", clip(-0.125, 12345)),
        ("m1", "e", " ", clip(0.75, 16000)),
    ]
    names = ("meeting_id", "audio_id", "text", "audio")
    shard = tmp_path / "test-0.parquet"
    pq.write_table(
        pa.table([list(c) for c in zip(*rows, strict=True)], names=names), shard
    )
    summary = module.build([shard], tmp_path, 0.5, 30.0)
    assert (summary["segments_all"], summary["segments"]) == (5, 3)
    want = {"a": (0.125, 16001), "b": (0.25, 8000), "d": (-0.125, 12345)}
    for row in read_jsonl(tmp_path / "ihm_test.jsonl"):
        audio = load_segment_audio(tmp_path / "wav", row)
        value, samples = want.pop(row["id"])
        assert len(audio) == samples and set(audio) == {value}
    assert not want
