# Weekly project status

Progress-report outline scaffolding: [`docs/paper/`](../paper/).

## 2026-11-23 to 2026-11-29

### Completed with evidence

- Submitted proposal and frozen agent guideline are available at repository
  root.
- Added AMI and VoxMM acquisition scripts.
- Downloaded AMI IHM Test: four Parquet shards, about 1.3 GB.
- Added project onboarding, phased task tracking, local-first experiment
  records, MLflow integration, and cross-agent collaboration rules.

### Results

- No model or scientific result has been produced yet.
- AMI acquisition completed successfully; VoxMM remains the primary-data
  blocker.

### Failures and lessons

- PEP 668 prevents direct installation into system Python; use a virtual
  environment.
- No local NVIDIA toolchain is visible; GPU feasibility must be measured on
  the eventual training machine.

### Decisions

- D001: retain the frozen controlled ASR study.
- D002: use local JSON/CSV evidence with optional MLflow.
- D003: support Cursor, Claude Code, and generic agents.
- D004: keep complete AMI conditional on the VoxMM fallback.

### Blockers

- Team: request/download authorized VoxMM v1.0.x metadata.
- Training host: provide T4-or-better GPU and working NVIDIA driver.

### Next actions

1. Obtain VoxMM metadata and run a five-video source-audio pilot.
2. Freeze the video-level split and scorer.
3. Audit filler tokenization.

### Test lock

Official VoxMM Test remains locked: **yes**.

---

## 2026-11-29 to 2026-11-29 (evening update)

### Completed with evidence

- Authorized VoxMM v1.0.0 archives recorded under `data/raw/large-dataset/`
  with inventory hashes in `docs/data/VOXMM_INVENTORY.md`.
- Labeling scheme documented in `docs/data/LABELING_SCHEME.md`.
- Dev-only interactive sample browser prepared in
  `project-introduction.html` (local/uncommitted until publication approval).
- Publication-approval guardrails added to `AGENTS.md` and
  `.cursor/rules/require-publication-approval.mdc`.

### Results

- No model or scientific evaluation result has been produced yet.
- Development-side inventory only: 247 Dev IDs, 42 Test IDs counted, Test
  transcripts unread.

### Failures and lessons

- Renamed repository roots can leave stale `.venv` shebang paths; repair or
  recreate the environment after directory renames.
- Agents must not commit, push, or deploy without explicit current-call
  approval.

### Decisions

- D005: local VoxMM archive drop location under `data/raw/large-dataset/`.

### Blockers

- Controlled VoxMM prepare/extract and usable-audio audit not yet recorded.
- Training host: provide T4-or-better GPU and working NVIDIA driver.
- Frozen scorer and video-level splits not yet implemented.

### Next actions

1. Run a five-video VoxMM usable-audio pilot and record the audit.
2. Freeze video-level train/validation splits and the filler scorer.
3. Execute the tracked AMI baseline for the first report-ready evidence file.

### Test lock

Official VoxMM Test remains locked: **yes**.

---

## 2026-11-29 measurement bootstrap

### Completed with evidence

- Environment validation and 14 tests passing in `.venv`.
- Five-video local VoxMM WAV pilot: 5/5 ok
  (`data/processed/voxmm/pilot/data_audit.json`).
- Deterministic Dev video split: 220 train / 27 validation.
- Content/verbatim references for pilot segments.
- Frozen filler lexicon/scorer and normalizer blind-spot tests.
- AMI baseline playground added
  (`scripts/playground_ami_baseline.py`, dry-run metrics written).

### Results

- Still no trained teacher/student result.
- Dry-run AMI metrics are schema rehearsal only.

### Blockers

- Full VoxMM usable-audio audit not yet run.
- Real AMI whisper baseline needs torch/transformers (and preferably GPU).

### Next actions

1. Install speech stack and run playground `--mode whisper --limit 2`.
2. Register/finish that run through `scripts/experiment.py`.
3. Complete full VoxMM usable-audio audit when ready.

### Test lock

Official VoxMM Test remains locked: **yes**.

---

## 2026-11-29 readiness push

### Completed with evidence

- Full Dev usable-audio audit: 247/247 ok (~101.6 h).
- AMI IHM test lexical filler inventory (no ASR).
- Whisper filler BPE inventory + weight-broadcast helper.
- Evidence snapshot for drafting: `docs/paper/EVIDENCE_SNAPSHOT.md`.
- Failure lessons F003–F005 recorded.

### Results

- Still no trained teacher/student result.
- Dry-run B0 rehearsal remains schema-only.
- AMI characterization: ~20.1% of IHM test segments contain lexicon fillers.

### Next actions

1. Install torch and run playground `--mode whisper --limit 2` for a real AMI ASR baseline.
2. Begin progress-report drafting from `docs/paper/EVIDENCE_SNAPSHOT.md`.

### Test lock

Official VoxMM Test remains locked: **yes**.

---

## 2026-11-29 progress-report draft

### Completed with evidence

- Generated a four-page IEEE-style progress report:
  `docs/paper/IEEE_PROGRESS_REPORT.pdf`.
- Preserved an editable print source:
  `docs/paper/IEEE_PROGRESS_REPORT.html`.
- Refreshed `docs/research/REPORT_EVIDENCE.generated.md` from immutable
  experiment records.
- Re-ran foundation validation and all 15 tests successfully before rendering.

### Reporting boundary

- The report is framed as data and measurement readiness.
- The completed B0 record is identified as dry-run schema rehearsal, not a
  model result.
- Real AMI Whisper baseline and all teacher/student distillation results remain
  pending.

### Test lock

Official VoxMM Test remains locked: **yes**.

---

## 2026-12-02 scorer-v2 integration

### Completed with evidence

- Integrated the scorer-v2 work from PR #2 locally without committing or
  publishing it.
- Accepted D006: standard Whisper English normalization for content WER,
  config-driven filler canonicalization, corpus micro-aggregation, and
  undefined 0/0 filler metrics.
- Froze alignment-based filler matching as primary and retained count matching
  as a diagnostic.
- Canonicalized `er`/`erm` to `uh`/`um`; the Dev-only annotation inventory
  contains 117 `er` and 240 `erm` events.
- Regenerated the dependency lock without the PR's macOS ARM platform target.
- Foundation validation passed and all 33 tests passed.
- Completed immutable scorer-v2 rehearsal run
  `20261202T095214Z-B0-a406411e`.

### Reporting boundary

- The prior scorer-v1 rehearsal `20261129T180714Z-B0-17f86534` remains
  preserved but is superseded for drafting.
- The new rehearsal validates scoring/tracking glue only. It is not a Whisper
  AMI model result.
- Real AMI ASR, teacher adaptation, and student distillation remain pending.

### Test lock

Official VoxMM Test remains locked: **yes**.

---

Append each new weekly update using `docs/templates/WEEKLY_UPDATE.md`. Do not
rewrite prior weeks to match later outcomes.
