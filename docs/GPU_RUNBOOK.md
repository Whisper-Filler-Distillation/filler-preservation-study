# GPU runbook (Colab or Evren)

Same commands on both; only the data location differs. VoxMM archives are
licensed: keep them in private storage (your Drive / the Evren disk), never in
the repo.

## 1. Setup

```bash
git clone https://github.com/Whisper-Filler-Distillation/filler-preservation-study.git
cd filler-preservation-study
git checkout feat/teacher-lora-student-init   # until merged
pip install -e ".[train]"                     # Colab already has torch
```

Place `vmm_metadata.zip`, `vmm_split.zip`, `vmm_wav.zip` in
`data/raw/large-dataset/` and the frozen split at
`data/processed/voxmm/splits/train_validation_by_video.json`.
On Colab: mount Drive and symlink, e.g.
`ln -s /content/drive/MyDrive/voxmm data/raw/large-dataset`.

## 2. Manifests and audio

```bash
python scripts/01b_build_segment_manifests.py
```

Check `data/processed/voxmm/manifests/summary.json`: segment counts after each
filter, hours, and missing WAVs.

## 3. Zero-shot baseline (B0-pre)

```bash
python scripts/06_eval.py --model openai/whisper-small.en \
  --output-dir artifacts/runs/<run_id>
```

## 4. Teacher pilot (200 steps), then full run

```bash
python scripts/02_train_teacher_lora.py --max-steps 200 --output-dir artifacts/runs/<run_id>
```

`metrics.json` reports steps/s, peak GPU memory and the estimated hours for the
configured steps. Lock `configs/teacher_lora.yaml` from it, then run without
`--max-steps`.

## 5. Gate (validation filler recall >= 50%)

```bash
python scripts/06_eval.py --model artifacts/runs/<run_id>/merged \
  --gate-recall 0.5 --output-dir artifacts/runs/<run_id>/eval_val
```

Wrap every run with `scripts/experiment.py start/finish` (see
`docs/EXPERIMENT_TRACKING.md`). Copy `artifacts/runs/<run_id>/` back to
private storage before the Colab session ends.

## 6. Students (after the gate passes)

```bash
python scripts/03_cache_pseudolabels.py --help   # teacher labels, resumable
python scripts/04_filter_audit_h2.py --help      # R1/R3 retained ids, H2 audit
python scripts/05_train_student.py --help        # --run R1|R2|R3|R4|R5|B1|B3
python scripts/06b_compare_runs.py --help        # paired video bootstrap
```

Lock `configs/distill.yaml` after a short speed check. Filter thresholds are
proposed in D007 and the remaining runs in D008 (`docs/research/DECISIONS.md`):
R4 takes `--filler-beta 2` or `4`, R5 takes `--recipe` with the validation-best
4-layer run. An interrupted student run
restarts from step 0.

## 7. AMI check and decoding control

```bash
pip install pyarrow soundfile
python scripts/00_download_ami.py --download
python scripts/01c_build_ami_manifest.py
python scripts/06_eval.py --model <model> --output-dir <out> \
  --manifest data/processed/ami/ihm_test.jsonl --audio-dir data/processed/ami/wav
python scripts/06_eval.py --model <model> --output-dir <out> --num-beams 5
python scripts/06_eval.py --model <model> --output-dir <out> --prompt "Um, ..."
```

## Smoke test on CPU (no GPU, a few rows)

```bash
python scripts/02_train_teacher_lora.py --model openai/whisper-tiny.en \
  --max-steps 2 --limit 4 --output-dir artifacts/smoke
python scripts/06_eval.py --model artifacts/smoke/merged --limit 4 \
  --output-dir artifacts/smoke/eval
```
