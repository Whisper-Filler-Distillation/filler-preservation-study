# Research decision log

Record choices that affect scientific interpretation, reproducibility, scope,
data, or infrastructure. Append entries; do not rewrite old decisions when a
choice changes. Supersede them with a new ID.

## D001 — Frozen research identity

- **Date:** 2026-11-29
- **Status:** accepted
- **Decision:** Implement the controlled ASR distillation study in
  `FINAL_PROJECT_GUIDELINE.md`; do not replace it with a chatbot or RAG topic.
- **Reason:** The submitted proposal and course requirements define the
  research question, experiment matrix, and deliverables.
- **Consequences:** New factors require an explicit later decision and cannot
  expand the frozen B0–B3/R1–R5 matrix by default.

## D002 — Local-first experiment evidence with MLflow

- **Date:** 2026-11-29
- **Status:** accepted
- **Decision:** Store authoritative run evidence as tracked JSON/CSV and mirror
  to local MLflow when available.
- **Reason:** Colleagues and agents must be able to understand runs without a
  hosted account or live tracking server.
- **Consequences:** MLflow failure does not invalidate local recording; large
  MLflow state and artifacts remain ignored.

## D003 — Cross-agent project contract

- **Date:** 2026-11-29
- **Status:** accepted
- **Decision:** Use `AGENTS.md` as the generic contract, `CLAUDE.md` as the
  Claude entry point, and canonical portable skills under `agent-skills/`.
- **Reason:** Cursor-only instructions would not satisfy collaboration with
  Claude Code and other agents.
- **Consequences:** Generated adapter copies must be synchronized and checked.

## D004 — Current data state

- **Date:** 2026-11-29
- **Status:** accepted
- **Decision:** Download only AMI IHM Test for the initial secondary check.
  Keep AMI train/validation conditional on the VoxMM fallback.
- **Reason:** Complete IHM is about 15–16 GB and is not required while VoxMM
  remains the intended primary corpus.
- **Consequences:** VoxMM access and usable-source-media audit are the active
  data blocker. Official VoxMM Test remains locked.

## D005 — Local VoxMM archive drop location

- **Date:** 2026-11-29
- **Status:** accepted
- **Decision:** Treat `data/raw/large-dataset/` as the current authorized
  VoxMM v1.0.0 drop location for metadata, WAV, face tracks, splits, and the
  interjection list. Keep archives ignored by git. Do not inspect official
  Test transcripts until validation freezes thresholds and beta.
- **Reason:** The authorized archives are present locally; continuing to
  describe VoxMM as an access blocker would misstate project status.
- **Alternatives considered:** Mass-extract WAVs into `data/raw/voxmm/`
  immediately; rejected until a controlled prepare/extract and usable-audio
  pilot are recorded.
- **Consequences:** Remaining data work is prepare/extract, usable-audio
  audit, frozen splits, and the scorer—not requesting access. Inventory and
  labeling docs under `docs/data/` are required reading.
- **Supersedes:** the “VoxMM access blocked” consequence of D004.

## Entry template

```markdown
## DNNN — Short title

- **Date:** YYYY-MM-DD
- **Status:** proposed | accepted | superseded
- **Decision:** What was chosen.
- **Reason:** Evidence and constraints.
- **Alternatives considered:** Relevant alternatives.
- **Consequences:** Required follow-up and interpretation.
- **Supersedes:** DNNN or none.
```
