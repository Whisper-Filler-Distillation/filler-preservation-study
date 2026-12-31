#!/usr/bin/env python3
"""Train a student: R1-R5, B1 or B3.

The encoder is the teacher's and stays frozen, so it runs once per batch and its
output feeds both decoders; KL needs no logit cache.

R4 needs --filler-beta. R5 takes data and loss from the validation-best 4-layer run,
given with --recipe (plus --filler-beta if that run is R4).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import yaml

from whisper_filler_distill.data.batching import SegmentCollator
from whisper_filler_distill.data.manifest import read_jsonl
from whisper_filler_distill.distill.filters import ids_sha256
from whisper_filler_distill.distill.losses import distillation_loss
from whisper_filler_distill.models.student import init_student

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED = PROJECT_ROOT / "data" / "processed" / "voxmm"
CONFIGS = PROJECT_ROOT / "configs"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run", required=True, choices=["R1", "R2", "R3", "R4", "R5", "B1", "B3"]
    )
    parser.add_argument("--recipe", choices=["R1", "R2", "R3", "R4"], help="R5 only")
    parser.add_argument("--filler-beta", type=float, help="R4 filler-event weight")
    parser.add_argument("--teacher", required=True, help="merged teacher directory")
    parser.add_argument("--pseudo-labels", type=Path, help="not needed for B1")
    parser.add_argument("--filter-dir", type=Path, help="output of step 04")
    parser.add_argument(
        "--manifest", type=Path, default=PROCESSED / "manifests" / "train.jsonl"
    )
    parser.add_argument("--audio-dir", type=Path, default=PROCESSED / "wav")
    parser.add_argument("--config", type=Path, default=CONFIGS / "distill.yaml")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, help="override config (speed check)")
    args = parser.parse_args()

    run = resolve_run(args.run, args.recipe, args.filler_beta)
    shared = _load(args.config)
    train = shared["train"]
    rows, label_field = select_rows(
        read_jsonl(args.manifest), run, args.pseudo_labels, args.filter_dir
    )
    ids = [r["id"] for r in rows]
    if len(rows) < train["batch_size"]:
        raise SystemExit(f"only {len(rows)} training segments")

    import torch
    from transformers import (
        WhisperForConditionalGeneration,
        WhisperProcessor,
        get_linear_schedule_with_warmup,
    )
    from transformers.models.whisper.modeling_whisper import shift_tokens_right

    max_steps = args.max_steps or train["max_steps"]
    loss_cfg = run.get("loss", {"pseudo_label_ce_weight": 1.0, "kl_weight": 0.0})
    kl_weight = loss_cfg["kl_weight"]
    filler_beta = loss_cfg.get("filler_beta")
    torch.manual_seed(run["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_fp16 = train["fp16"] and device == "cuda"

    processor = WhisperProcessor.from_pretrained(args.teacher)
    teacher = WhisperForConditionalGeneration.from_pretrained(args.teacher)
    student = init_student(teacher, run["student"]["decoder_layers"]).to(device)
    teacher.requires_grad_(False)
    teacher.to(device, torch.float16 if use_fp16 else torch.float32).eval()
    trainable = [p for p in student.parameters() if p.requires_grad]
    config = student.config

    loader = torch.utils.data.DataLoader(
        rows,
        batch_size=train["batch_size"],
        shuffle=True,
        collate_fn=SegmentCollator(
            processor,
            args.audio_dir,
            label_field,
            shared["max_label_tokens"],
            config.decoder_start_token_id,
            filler_beta=filler_beta,
        ),
        num_workers=train["num_workers"],
        drop_last=True,
        generator=torch.Generator().manual_seed(run["seed"]),
    )
    optim = torch.optim.AdamW(
        trainable, lr=train["learning_rate"], weight_decay=train["weight_decay"]
    )
    sched = get_linear_schedule_with_warmup(optim, train["warmup_steps"], max_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "train_ids.txt").write_text(
        "\n".join(ids) + "\n", encoding="utf-8"
    )
    step, start, weighted_tokens = 0, time.time(), 0
    student.train()
    # shortcut: no mid-run resume; add optimizer checkpoints if a run outlives a
    # Colab session.
    with (args.output_dir / "train_log.jsonl").open("w", encoding="utf-8") as log:
        while step < max_steps:
            for batch in loader:
                labels = batch["labels"].to(device)
                decoder_ids = shift_tokens_right(
                    labels, config.pad_token_id, config.decoder_start_token_id
                )
                with torch.no_grad():
                    encoded = teacher.model.encoder(
                        batch["input_features"].to(device, teacher.dtype)
                    ).last_hidden_state
                    teacher_logits = (
                        teacher(
                            encoder_outputs=(encoded,), decoder_input_ids=decoder_ids
                        ).logits
                        if kl_weight
                        else None
                    )
                with torch.autocast(device, dtype=torch.float16, enabled=use_fp16):
                    logits = student(
                        encoder_outputs=(encoded,),
                        decoder_input_ids=decoder_ids,
                        use_cache=False,
                    ).logits
                token_weights = batch.get("token_weights")
                if token_weights is not None:
                    weighted_tokens += int((token_weights > 1).sum())
                    token_weights = token_weights.to(device)
                loss, ce, kl = distillation_loss(
                    logits,
                    labels,
                    ce_weight=loss_cfg["pseudo_label_ce_weight"],
                    kl_weight=kl_weight,
                    teacher_logits=teacher_logits,
                    temperature=loss_cfg.get("temperature", 2.0),
                    token_weights=token_weights,
                )
                if not math.isfinite(loss.item()):
                    raise RuntimeError(f"non-finite loss at step {step}")
                scaler.scale(loss).backward()
                scaler.unscale_(optim)
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                scaler.step(optim)
                scaler.update()
                optim.zero_grad(set_to_none=True)
                sched.step()
                step += 1
                if step % train["log_every"] == 0 or step == max_steps:
                    entry = {
                        "step": step,
                        "loss": loss.item(),
                        "ce": ce.item(),
                        "kl": kl.item(),
                        "elapsed_s": round(time.time() - start, 1),
                    }
                    log.write(json.dumps(entry) + "\n")
                    log.flush()
                    print(entry, flush=True)
                if step >= max_steps:
                    break

    elapsed = time.time() - start
    student.save_pretrained(args.output_dir / "model")
    processor.save_pretrained(args.output_dir / "model")
    metrics = {
        "run": args.run,
        "recipe": args.recipe,
        "filler_beta": filler_beta,
        "weighted_filler_tokens": weighted_tokens,
        "teacher": args.teacher,
        "train_ids_sha256": ids_sha256(ids),
        "steps": step,
        "train_segments": len(rows),
        "train_hours": round(sum(r["end"] - r["start"] for r in rows) / 3600, 2),
        "epochs": round(step * train["batch_size"] / len(rows), 3),
        "parameters": sum(p.numel() for p in student.parameters()),
        "trainable_parameters": sum(p.numel() for p in trainable),
        "elapsed_s": round(elapsed, 1),
        "steps_per_s": round(step / elapsed, 4),
        "est_hours_for_config_steps": round(
            train["max_steps"] / (step / elapsed) / 3600, 2
        ),
        "peak_gpu_mem_gb": (
            round(torch.cuda.max_memory_allocated() / 1e9, 2)
            if device == "cuda"
            else None
        ),
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))
    return 0


def resolve_run(name: str, recipe: str | None, filler_beta: float | None) -> dict:
    """Run config with R5's recipe and R4's beta filled in."""
    run = _load(CONFIGS / "experiments" / f"{name}.yaml")
    if (name == "R5") != (recipe is not None):
        raise SystemExit("--recipe is required for R5 and only for R5")
    if name == "R5":
        source = _load(CONFIGS / "experiments" / f"{recipe}.yaml")
        run["data"] = {"retained_ids_from": recipe, **source["data"]}
        run["loss"] = source["loss"]
    if (name == "R4" or recipe == "R4") != (filler_beta is not None):
        raise SystemExit("--filler-beta is required for the R4 recipe and only for it")
    if filler_beta is not None:
        if filler_beta not in run["loss"]["filler_beta_candidates"]:
            raise SystemExit("--filler-beta is not one of filler_beta_candidates")
        run["loss"]["filler_beta"] = filler_beta
    return run


def hour_matched(rows: list[dict], target_seconds: float, seed: int) -> list[dict]:
    """Random subset, in manifest order, that just reaches the target duration."""
    order = random.Random(seed).sample(range(len(rows)), len(rows))
    keep, total = set(), 0.0
    for i in order:
        if total >= target_seconds:
            break
        keep.add(i)
        total += rows[i]["end"] - rows[i]["start"]
    return [r for i, r in enumerate(rows) if i in keep]


def select_rows(
    rows: list[dict], run: dict, pseudo_labels: Path | None, filter_dir: Path | None
) -> tuple[list[dict], str]:
    """Training rows and the label field for one run config."""
    data = run["data"]
    if data.get("labels") == "human_verbatim_ref":
        return rows, "verbatim_ref"
    if pseudo_labels is None:
        raise SystemExit("--pseudo-labels is required for this run")
    labels = {r["id"]: r["pseudo_label"] for r in read_jsonl(pseudo_labels)}
    match = data.get("hour_match_to")
    if data.get("filter") != "none" or match:
        if filter_dir is None:
            raise SystemExit("--filter-dir is required for this run")
        if match:  # B3: no filter, but the hours of the run it is compared with
            data = _load(CONFIGS / "experiments" / f"{match}.yaml")["data"]
        source = data.get("retained_ids_from", run["run_family"])
        ids = (
            (filter_dir / f"retained_{source}.txt").read_text(encoding="utf-8").split()
        )
        audit = json.loads((filter_dir / "audit.json").read_text(encoding="utf-8"))
        if ids_sha256(ids) != audit["filters"][source]["retained_ids_sha256"]:
            raise SystemExit(f"retained_{source}.txt does not match audit.json")
        keep = set(ids)
        retained = [r for r in rows if r["id"] in keep]
        if len(retained) != len(keep):
            raise SystemExit("retained ids are missing from the manifest")
        if match:
            hours = sum(r["end"] - r["start"] for r in retained)
            rows = hour_matched(rows, hours, run["seed"])
        else:
            rows = retained
    return [{**r, "pseudo_label": labels[r["id"]]} for r in rows], "pseudo_label"


def _load(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    raise SystemExit(main())
