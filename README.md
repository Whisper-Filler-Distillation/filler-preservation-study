# What Does Distillation Lose?

**Project website:** [whisper-filler-distillation.github.io/filler-preservation-study](https://whisper-filler-distillation.github.io/filler-preservation-study/)

**AIE640 — Artificial Intelligence Applications**

A controlled study of whether Distil-Whisper-style compression preserves
lexical fillers such as **uh**, **um**, **hmm**, and **mhm**.

## Project in one paragraph

Whisper's standard English normalizer removes fillers before calculating word
error rate (WER). A transcript can therefore omit every filler and still
receive an excellent normalized WER. This project adapts a filler-preserving
Whisper teacher, distills it into matched 4- and 2-decoder-layer students, and
measures what compression loses. It then tests two mitigations: filler-aware
sample selection and filler-event-weighted distillation.

The study reports both content accuracy and verbatim fidelity. A negative
result is valid when the frozen evaluation protocol is followed.

## Current status

- [x] Teacher, students R1-R5 and baselines B1 and B3 trained
- [x] Official VoxMM Test, AMI check, decoding control, size and speed
- [x] Speaker and error breakdown, working demo
- [ ] Blind human ratings by two raters (`notebooks/06_human_rating.ipynb`)
- [ ] Final report and presentation

**Main finding.** A 4-layer student keeps almost all of its teacher's filler recall
(88.7% against 89.3% on the official Test) and loses more on ordinary words. The
filler-aware filter raised filler precision on validation, but not on the official Test.
Tables: [docs/research/RESULTS.md](docs/research/RESULTS.md).

## Demo

Audio in, teacher and student transcripts side by side, with both WERs, filler F1,
latency and model size. Needs `ffmpeg`; a GPU is optional.

```bash
python -m pip install -e ".[train,demo]" "transformers==4.57.6" "peft==0.22.0"
python scripts/08_demo.py --teacher <teacher folder> --student <student folder> --ui
```

Open <http://127.0.0.1:7860>. Model folders hold `model.safetensors` and the processor
files written by scripts 02 and 05. To try the page without trained models, pass
`openai/whisper-small.en` and `openai/whisper-tiny.en`; these omit most fillers.

## Reproduce the study

VoxMM needs authorized access ([DATA_DOWNLOAD.md](DATA_DOWNLOAD.md)). Commands are in
[docs/GPU_RUNBOOK.md](docs/GPU_RUNBOOK.md). The Colab notebooks in
[notebooks/](notebooks/) ran the tracked experiments; their text is in Turkish and their
outputs are removed.

| Step | Script | Notebook |
|---|---|---|
| Splits and segment lists | `01_prepare_splits.py`, `01b_build_segment_manifests.py` | every notebook |
| Teacher and recall gate | `02_train_teacher_lora.py`, `06_eval.py` | `01_teacher` |
| Pseudo-labels, filter audit | `03_cache_pseudolabels.py`, `04_filter_audit_h2.py` | `02_students` |
| R1, R2, count-filter R3, B1 | `05_train_student.py` | `02_students` |
| B3 | `05_train_student.py` | `03_b3_r4` |
| Alignment-filter R3, R4, R5, AMI, decoding, Test | `05_train_student.py`, `06_eval.py`, `06b_compare_runs.py` | `04_final_runs` |
| Size, speed, filler types, domains | | `05_speed_breakdown` |
| Speaker and error breakdown | `09_speaker_error_breakdown.py` | |
| Blind human rating | | `06_human_rating` |

## Hard scientific rules

1. Split VoxMM by **video**, never by utterance.
2. Do not inspect official VoxMM Test outputs until thresholds and the filler
   weight are frozen on validation.
3. Use Whisper normalization only for normalized content WER, never for filler
   metrics.
4. R2 must use the exact retained example IDs from R1.
5. Log retained hours, filler prevalence, and domain mix for every filter.
6. Report filler insertions separately whenever filler weighting is used.
7. Do not add custom filler tokens to Whisper's vocabulary.
8. Hedge novelty claims and cite the closest work.

Agents and collaborators must read [AGENTS.md](AGENTS.md) before changing
experiments or research claims.

## Quick start

The recommended environment is Python 3.11.

```bash
cd /path/to/filler-preservation-study
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.lock
python -m pip install -e . --no-deps
```

If Python 3.11 is unavailable, install it before creating the environment.
For training, evaluation and the demo, also install the `train` and `demo` extras
(see Demo).

Validate the local setup:

```bash
python scripts/validate_foundation.py
pytest
```

For detailed instructions, see [docs/SETUP.md](docs/SETUP.md).
For a complete synthetic success/failure exercise, see
[docs/WALKTHROUGH.md](docs/WALKTHROUGH.md).

## Data

### AMI

The cleaner IHM test split has already been downloaded under
`data/raw/ami/`. Raw data is ignored by git.

Preview or download selected AMI files:

```bash
python scripts/00_download_ami.py
python scripts/00_download_ami.py --download
```

### VoxMM

VoxMM is the primary corpus. Authorized v1.0.0 archives are present locally
under `data/raw/large-dataset/`. Inventory, hashes, and Test-lock notes are in
[docs/data/VOXMM_INVENTORY.md](docs/data/VOXMM_INVENTORY.md). Annotation rules
are in [docs/data/LABELING_SCHEME.md](docs/data/LABELING_SCHEME.md).

Dev usable-audio audit is complete (247/247).
Re-run local audits with `scripts/00_audit_local_voxmm_wavs.py`. If you need
the older combined-archive prepare path:

```bash
python scripts/00_prepare_voxmm.py \
  --archive /path/to/authorized/VoxMM.zip

python scripts/00_prepare_voxmm.py \
  --download-audio \
  --acknowledge-source-rights
```

Full instructions and licensing notes are in
[DATA_DOWNLOAD.md](DATA_DOWNLOAD.md).

## Experiment workflow

Each run receives an immutable ID and a tracked evidence record. Large logs,
MLflow state, checkpoints, and cached model outputs remain under ignored
`artifacts/`.

Start the local MLflow dashboard:

```bash
mlflow server \
  --backend-store-uri sqlite:///artifacts/mlflow/mlflow.db \
  --default-artifact-root ./artifacts/mlflow/artifacts \
  --host 127.0.0.1 \
  --port 5000
```

In another terminal:

```bash
# Create a run record
python scripts/experiment.py start \
  --run-family R1 \
  --config configs/experiments/R1.yaml \
  --command "python scripts/05_train_student.py --run R1"

# Record a successful synthetic/example result
python scripts/experiment.py finish \
  --run-id <RUN_ID> \
  --metrics examples/metrics.success.json \
  --notes "Validation-only example"

# Or record a failure without deleting evidence
python scripts/experiment.py fail \
  --run-id <RUN_ID> \
  --category infrastructure \
  --reason "CUDA out of memory during pilot"

python scripts/experiment.py status
python scripts/experiment.py compare --run-family R1
```

See [docs/EXPERIMENT_TRACKING.md](docs/EXPERIMENT_TRACKING.md) for the complete
schema and workflow.

## Repository map

```text
.
├── AGENTS.md                  # Rules for all human and AI collaborators
├── CLAUDE.md                  # Claude Code entry point
├── TODO.md                    # Phased tasks and acceptance evidence
├── DATA_DOWNLOAD.md           # Dataset acquisition guide
├── agent-skills/              # Canonical portable agent skills
├── configs/experiments/       # Frozen run-family configurations
├── docs/                      # Setup, tracking, literature, and logs
├── notebooks/                 # Colab notebooks of the tracked runs, outputs removed
├── experiments/               # Small tracked run records and ledger
├── scripts/                   # Data, experiment, and validation CLIs
├── src/whisper_filler_distill/# Reusable Python package
├── tests/                     # Foundation tests
└── artifacts/                 # Ignored logs, MLflow data, and checkpoints
```

## Experiment matrix

- **B0:** LoRA-adapted teacher
- **B1:** 4-layer student trained on human verbatim references
- **B2 / R2:** standard Distil-Whisper recipe
- **B3:** R2 without the normalized-WER filter
- **R1:** pseudo-label cross-entropy + normalized-WER filter
- **R2:** R1 + KL loss on identical retained examples
- **R3:** R2 + filler-aware dual filter
- **R4:** R3 + whole-word filler-event weighting
- **R5:** 2-layer capacity stress test using the best validated recipe

## Evaluation summary

Primary metrics:

- Normalized content WER
- Verbatim lexical WER
- Filler precision, recall, and F1
- Filler insertion, deletion, and substitution rates
- Teacher–student paired deltas
- Parameters, serialized size, peak VRAM, and real-time factor

Uncertainty is estimated with paired cluster bootstrap at the video level for
VoxMM and meeting level for AMI.

## Collaboration and agent skills

- Human workflow: [docs/COLLABORATION.md](docs/COLLABORATION.md)
- Generic agents: [AGENTS.md](AGENTS.md)
- Claude Code: [CLAUDE.md](CLAUDE.md)
- Portable skills: [agent-skills/](agent-skills/)

The skills cover experiment execution, comparison, research updates, and
reproducibility audits. They are intentionally reusable in other research
courses.

## Course deliverables

- Reproducible codebase
- Held-out evaluation with baselines and ablations
- Working audio-in teacher-versus-student demo
- 15–20 page report
- 15-minute presentation plus 5-minute Q&A

Progress-report drafting scaffolding (outline and evidence pointers only) lives
under [docs/paper/](docs/paper/).

The submitted proposal and `FINAL_PROJECT_GUIDELINE.md` at the repository root
remain the scientific sources of truth.
