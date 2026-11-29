# Weekly project status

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

Append each new weekly update using `docs/templates/WEEKLY_UPDATE.md`. Do not
rewrite prior weeks to match later outcomes.
