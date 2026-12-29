#!/usr/bin/env python3
"""Train the teacher with LoRA on VoxMM train, then merge the adapters.

Pilot (throughput/memory, guideline 4.3):
  python scripts/02_train_teacher_lora.py --max-steps 200 --output-dir <run_dir>
Then check the 50% filler-recall gate with scripts/06_eval.py on <output>/merged.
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

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED = PROJECT_ROOT / "data" / "processed" / "voxmm"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=PROJECT_ROOT / "configs" / "teacher_lora.yaml"
    )
    parser.add_argument(
        "--train-manifest", type=Path, default=PROCESSED / "manifests" / "train.jsonl"
    )
    parser.add_argument("--audio-dir", type=Path, default=PROCESSED / "wav")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, help="override config (pilot: 200)")
    parser.add_argument(
        "--limit", type=int, help="use only the first N rows (smoke test)"
    )
    parser.add_argument(
        "--model", help="override config model (smoke test: openai/whisper-tiny.en)"
    )
    args = parser.parse_args()

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import (
        WhisperForConditionalGeneration,
        WhisperProcessor,
        get_linear_schedule_with_warmup,
    )

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    train = cfg["train"]
    max_steps = args.max_steps or train["max_steps"]
    model_name = args.model or cfg["model"]
    # The pinned hash belongs to the config model, not to an override.
    revision = None if args.model else cfg["revision"]
    random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_fp16 = train["fp16"] and device == "cuda"

    rows = read_jsonl(args.train_manifest)[: args.limit]
    processor = WhisperProcessor.from_pretrained(model_name, revision=revision)
    model = WhisperForConditionalGeneration.from_pretrained(
        model_name, revision=revision
    )
    lora = cfg["lora"]
    model = get_peft_model(
        model,
        LoraConfig(
            r=lora["r"],
            lora_alpha=lora["alpha"],
            lora_dropout=lora["dropout"],
            target_modules=lora["target_modules"],
        ),
    ).to(device)
    model.print_trainable_parameters()

    collate = SegmentCollator(
        processor,
        args.audio_dir,
        cfg["labels"],
        cfg["max_label_tokens"],
        model.config.decoder_start_token_id,
    )
    loader = torch.utils.data.DataLoader(
        rows,
        batch_size=train["batch_size"],
        shuffle=True,
        collate_fn=collate,
        num_workers=train["num_workers"],
        drop_last=len(rows) >= train["batch_size"],
        generator=torch.Generator().manual_seed(cfg["seed"]),
    )
    optim = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=train["learning_rate"],
        weight_decay=train["weight_decay"],
    )
    sched = get_linear_schedule_with_warmup(optim, train["warmup_steps"], max_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.output_dir / "train_log.jsonl"
    accum = train["grad_accum"]
    step, micro = 0, 0
    start = time.time()
    model.train()
    with log_path.open("w", encoding="utf-8") as log:
        while step < max_steps:
            for batch in loader:
                batch = {k: v.to(device) for k, v in batch.items()}
                with torch.autocast(device, dtype=torch.float16, enabled=use_fp16):
                    loss = model(**batch).loss / accum
                if not math.isfinite(loss.item()):
                    raise RuntimeError(f"non-finite loss at step {step}")
                scaler.scale(loss).backward()
                micro += 1
                if micro % accum:
                    continue
                scaler.unscale_(optim)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optim)
                scaler.update()
                optim.zero_grad(set_to_none=True)
                sched.step()
                step += 1
                if step % train["log_every"] == 0 or step == max_steps:
                    entry = {
                        "step": step,
                        "loss": loss.item() * accum,
                        "lr": sched.get_last_lr()[0],
                        "elapsed_s": round(time.time() - start, 1),
                    }
                    log.write(json.dumps(entry) + "\n")
                    log.flush()
                    print(entry)
                if step % train["save_every"] == 0:
                    model.save_pretrained(args.output_dir / f"adapter-step{step}")
                if step >= max_steps:
                    break

    elapsed = time.time() - start
    model.save_pretrained(args.output_dir / "adapter")
    merged = model.merge_and_unload()
    merged.save_pretrained(args.output_dir / "merged")
    processor.save_pretrained(args.output_dir / "merged")

    batch_rows = train["batch_size"] * accum
    metrics = {
        "model": model_name,
        "steps": step,
        "train_rows": len(rows),
        "epochs": round(step * batch_rows / max(len(rows), 1), 3),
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
        "device": torch.cuda.get_device_name() if device == "cuda" else "cpu",
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
