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

**Progress-report readiness:** the repository can support a progress report
framed as **data and measurement readiness**. Remaining scientific gaps are a
real Whisper AMI ASR baseline (needs `torch`) and any distillation results.

- [x] Submitted project proposal
- [x] Data download scripts and experiment-tracking foundation
- [x] AMI IHM test split downloaded (4 Parquet shards, about 1.3 GB)
- [x] Authorized VoxMM v1.0.0 archives under `data/raw/large-dataset/`
- [x] Five-video local VoxMM WAV pilot (5/5 usable)
- [x] Full VoxMM Dev usable-audio audit (**247/247**, ~101.6 h)
- [x] Frozen Dev video-level splits (220/27), references, and schema-v2 scorer
- [x] Official Whisper-normalizer tests, alignment-based filler matching, and
      Whisper filler BPE / weight-broadcast audit
- [x] AMI IHM lexical filler inventory without ASR (~20.1% filler-bearing segments)
- [x] Scorer-v2 dry-run + tracked rehearsal `20261202T095214Z-B0-a406411e`
- [x] Foundation validation green; **33** tests passing
- [x] Drafting aids: `docs/paper/EVIDENCE_SNAPSHOT.md`, outline, failure notes
- [ ] Real Whisper AMI ASR baseline (`playground_ami_baseline.py --mode whisper`)
- [ ] Teacher and student training / distillation results
- [ ] Final evaluation, demo, report, and presentation

See [TODO.md](TODO.md) for the complete phased tracker. Draft from
[docs/paper/EVIDENCE_SNAPSHOT.md](docs/paper/EVIDENCE_SNAPSHOT.md).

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
Training dependencies will be added only when the corresponding model code is
implemented.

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

Dev usable-audio audit is complete (247/247). Official Test remains locked.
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

## Immediate AMI baseline plan

Measurement readiness for a progress report is in place. Already completed:

- AMI IHM lexical filler inventory (no ASR):
  `data/processed/ami/ihm_test_filler_inventory.json`
- Metric schema + playground dry-run:
  `scripts/playground_ami_baseline.py`
- Tracked scorer-v2 rehearsal run: `20261202T095214Z-B0-a406411e`
  (alignment matching; **not** a model result)
- The earlier scorer-v1 rehearsal `20261129T180714Z-B0-17f86534` is retained
  for provenance but superseded for drafting.
- Report evidence index:
  `docs/research/REPORT_EVIDENCE.generated.md`

What remains for the scientific AMI ASR baseline is installing `torch` and
running:

```bash
python scripts/playground_ami_baseline.py --mode dry_run
python scripts/playground_ami_baseline.py --mode whisper --limit 2
python scripts/experiment.py start \
  --run-family B0 \
  --config configs/experiments/B0.yaml \
  --command "python scripts/playground_ami_baseline.py --mode whisper --limit 2"
python scripts/experiment.py finish \
  --run-id <RUN_ID> \
  --metrics artifacts/playground/ami_baseline/metrics.whisper.tracking.json
```

See [docs/PLAYGROUND_AMI_BASELINE.md](docs/PLAYGROUND_AMI_BASELINE.md).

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
├── experiments/               # Small tracked run records and ledger
├── scripts/                   # Data, experiment, and validation CLIs
├── src/whisper_filler_distill/# Reusable Python package
├── tests/                     # Foundation tests
└── artifacts/                 # Ignored logs, MLflow data, and checkpoints
```

## Planned experiment matrix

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
