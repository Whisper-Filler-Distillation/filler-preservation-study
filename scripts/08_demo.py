#!/usr/bin/env python3
"""Audio in, teacher and student transcripts side by side, with live scores.

One file, in the terminal:
    python scripts/08_demo.py --teacher DIR --student DIR --audio clip.wav \
        --reference "so um we start"

Browser page with microphone input (pip install -e ".[train,demo]"):
    python scripts/08_demo.py --teacher DIR --student DIR --ui

Prepared clips from the public AMI test set (scripts/01c_build_ami_manifest.py first).
They are picked by their references only, then transcribed once as a backup:
    python scripts/08_demo.py --teacher DIR --student DIR --prepare

DIR is a training run's model folder, or a Hub name such as openai/whisper-small.en.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np

from whisper_filler_distill.data.manifest import load_segment_audio, read_jsonl
from whisper_filler_distill.demo import (
    RATE,
    compare,
    mark_fillers,
    model_size_mb,
    read_audio,
)
from whisper_filler_distill.eval.decode import load_whisper

PROJECT_ROOT = Path(__file__).resolve().parents[1]
AMI = PROJECT_ROOT / "data" / "processed" / "ami"
CLIPS = PROJECT_ROOT / "artifacts" / "demo"
METRICS = (
    ("content_wer", "Normalized WER (fillers deleted)", "{:.1%}"),
    ("verbatim_wer", "Verbatim WER (fillers kept)", "{:.1%}"),
    ("filler_f1", "Filler F1", "{:.1%}"),
    ("fillers", "Fillers written", "{}"),
    ("latency_s", "Latency (s)", "{:.2f}"),
    ("real_time_factor", "Real-time factor", "{:.2f}"),
    ("size_mb", "Model size (MB)", "{:.0f}"),
)


def table(result: dict) -> list[list[str]]:
    """One row per metric; scores are left out without a reference, 0/0 is n/a."""
    rows = []
    for key, title, form in METRICS:
        if all(key in r for r in result.values()):
            values = [r[key] for r in result.values()]
            rows.append(
                [title, *("n/a" if v is None else form.format(v) for v in values)]
            )
    return rows


def pick_clips(rows: list[dict]) -> list[dict]:
    """Four clips with at least two fillers and one without, one per meeting."""
    random.Random(640).shuffle(rows)
    wanted, picked, meetings = [True] * 4 + [False], [], set()
    for row in rows:
        fillers = sum(tag is not None for _, tag in mark_fillers(row["verbatim_ref"]))
        usable = (
            4 <= row["end"] - row["start"] <= 12
            and len(row["verbatim_ref"].split()) >= 8
            and row["video_id"] not in meetings
        )
        kind = True if fillers >= 2 else False if fillers == 0 else None
        if usable and kind in wanted:
            wanted.remove(kind)
            meetings.add(row["video_id"])
            picked.append(row)
    if wanted:
        raise SystemExit("not enough suitable AMI segments")
    return picked


def prepare(models: dict) -> None:
    import soundfile as sf

    CLIPS.mkdir(parents=True, exist_ok=True)
    clips = []
    for i, row in enumerate(pick_clips(read_jsonl(AMI / "ihm_test.jsonl")), 1):
        path = CLIPS / f"ami_{i}.wav"
        sf.write(path, load_segment_audio(AMI / "wav", row), RATE)
        reference = row["verbatim_ref"].lower()
        clips.append(
            {
                "file": path.name,
                "source": row["id"],
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "reference": reference,
                "precomputed": compare(models, read_audio(path), reference),
            }
        )
        print(path.name, "|", reference)
    (CLIPS / "clips.json").write_text(json.dumps(clips, indent=2), encoding="utf-8")


def launch(models: dict, port: int) -> None:
    import gradio as gr

    def run(path, reference):
        if not path:
            raise gr.Error("Record or upload a clip first.")
        try:
            result = compare(models, read_audio(path), reference or "")
        except ValueError as error:
            raise gr.Error(str(error)) from error
        marked = [mark_fillers(r["transcript"]) for r in result.values()]
        return *marked, gr.Dataframe(table(result), headers=["", *result])

    clips = CLIPS / "clips.json"
    examples = (
        [
            [str(CLIPS / c["file"]), c["reference"]]
            for c in json.loads(clips.read_text(encoding="utf-8"))
        ]
        if clips.is_file()
        else None
    )
    with gr.Blocks(title="Filler preservation demo") as page:
        gr.Markdown(
            "# What does distillation lose?\n"
            "Fillers (uh, um, hmm, mhm, mm) are highlighted. Scores need a reference "
            "that contains every spoken filler."
        )
        with gr.Row():
            audio = gr.Audio(
                sources=["microphone", "upload"], type="filepath", label="Audio (≤30 s)"
            )
            reference = gr.Textbox(label="What was actually said (optional)", lines=4)
        button = gr.Button("Transcribe with both models", variant="primary")
        with gr.Row():
            outputs = [
                gr.HighlightedText(
                    label=label, color_map={"filler": "orange"}, show_legend=False
                )
                for label in models
            ]
        scores = gr.Dataframe(headers=["", *models], interactive=False)
        button.click(run, [audio, reference], [*outputs, scores])
        if examples:
            gr.Examples(examples, [audio, reference], label="AMI clips")
    # Local only: no public link, so recordings stay on this machine.
    page.launch(server_name="127.0.0.1", server_port=port, share=False)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--teacher", required=True)
    parser.add_argument("--student", required=True)
    parser.add_argument("--audio", type=Path)
    parser.add_argument("--reference", default="", help="verbatim reference text")
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--ui", action="store_true")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    if not (args.audio or args.prepare or args.ui):
        parser.error("choose --audio, --prepare or --ui")

    models = {}
    for role, name in (("Teacher", args.teacher), ("Student", args.student)):
        model, processor = load_whisper(name)
        label = f"{role} ({model.config.decoder_layers} decoder layers)"
        models[label] = (model, processor, model_size_mb(name, model))
    # The first call is slower; keep it out of the displayed latency.
    compare(models, np.zeros(RATE, dtype=np.float32))

    if args.prepare:
        prepare(models)
    if args.audio:
        result = compare(models, read_audio(args.audio), args.reference)
        for label, row in result.items():
            print(f"\n{label}\n  {row['transcript']}")
        print()
        for title, *values in table(result):
            print(f"{title:34s}", *(f"{v:>10s}" for v in values))
    if args.ui:
        launch(models, args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
