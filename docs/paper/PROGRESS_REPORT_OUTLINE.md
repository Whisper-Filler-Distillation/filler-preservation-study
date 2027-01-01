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
- Full Dev usable-audio audit: 247/247, ~101.6 h; official Test locked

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
1. Install/pin the speech stack and run a real Whisper AMI smoke baseline
2. Pin model revisions, Distil-Whisper commit, environment, and seeds
3. Implement 4-/2-layer student initialization and the 200-step compute pilot
4. Adapt and gate the teacher before pseudo-label generation
5. Run the H2 filter audit, then the frozen sequential experiment matrix
   - Playground: `scripts/playground_ami_baseline.py` and
     `docs/PLAYGROUND_AMI_BASELINE.md`

## 7. Blockers and Test lock

- Official VoxMM Test remains locked: yes
- GPU host still required for training
- No completed model-bearing scientific runs yet; scorer-v2 dry-run evidence
  is schema rehearsal only (`docs/research/REPORT_EVIDENCE.generated.md`)

## 8. References to cite when drafting

- Pointer: `docs/research/LITERATURE_LEDGER.md`
- Closest work: Ginjala 2026, Kordt 2026; novelty threat Lin 2025
- Hedge with “to our knowledge”
