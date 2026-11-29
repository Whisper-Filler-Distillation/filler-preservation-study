# Progress report outline

Use this as a skeleton when drafting begins. Fill sections only with linked
evidence. Leave missing results explicitly marked as pending.

## 1. Project goals

- Pointers: `README.md`, `FINAL_PROJECT_GUIDELINE.md` §2
- One-paragraph problem: fillers deleted by Whisper normalization; distillation
  may copy that blindness
- Research questions H1–H5 remain hypotheses, not findings

## 2. Dataset description

- Pointers: `docs/data/VOXMM_INVENTORY.md`, `DATA_DOWNLOAD.md`
- Local VoxMM v1.0.0 drop: `data/raw/large-dataset/`
- Counts: 247 Dev videos, 42 Test IDs counted only, 289 WAV/metadata files
- Secondary AMI IHM test download: `data/raw/ami/download_manifest.json`
- State clearly: usable-audio pilot / full audit still pending

## 3. Labeling scheme

- Pointer: `docs/data/LABELING_SCHEME.md`
- `{...}` interjections, `<...>` disfluencies, numeric pairs
- Full interjection list vs frozen filler lexicon distinction
- Content vs verbatim reference plan

## 4. Interactive sampling work completed

- Pointer: `project-introduction.html#dataset`
- Regenerator: `scripts/build_voxmm_dev_samples.py`
- Embedded balanced Dev-only sample: 62 utterances, 12 domains, 38 filler /
  24 clean, Test never inspected
- Role: contributor understanding and drafting aid, not evaluation evidence

## 5. Infrastructure and reproducibility

- Pointers: `docs/EXPERIMENT_TRACKING.md`, `AGENTS.md`, `docs/SETUP.md`
- Local-first experiment records + optional MLflow
- Publication-approval rule: no commit/push/deploy without explicit approval

## 6. Immediate next steps

- Pointers: `TODO.md`, `docs/research/WEEKLY_STATUS.md`
1. Environment verification recorded as complete
2. VoxMM prepare/extract + five-video usable-audio pilot
3. Frozen video-level Dev splits + content/verbatim refs
4. Frozen filler scorer + normalizer blind-spot tests
5. First tracked AMI baseline run + report-ready evidence file
   - Playground: `scripts/playground_ami_baseline.py` and
     `docs/PLAYGROUND_AMI_BASELINE.md`

## 7. Blockers and Test lock

- Official VoxMM Test remains locked: yes
- GPU host still required for training
- No completed scientific runs yet
  (`docs/research/REPORT_EVIDENCE.generated.md`)

## 8. References to cite when drafting

- Pointer: `docs/research/LITERATURE_LEDGER.md`
- Closest work: Ginjala 2026, Kordt 2026; novelty threat Lin 2025
- Hedge with “to our knowledge”
