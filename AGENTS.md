# Instructions for collaborators and AI agents

## Mission

Implement the frozen controlled ASR distillation study. Do not turn it into a
generic chatbot, RAG application, or unrestricted experiment grid.

## Read first

1. `FINAL_PROJECT_GUIDELINE.md`
2. `README.md`
3. `TODO.md`
4. `docs/EXPERIMENT_TRACKING.md`

## Non-negotiable scientific rules

- Split VoxMM by video, stratified by domain and filler rate.
- Keep official VoxMM Test locked until validation freezes all choices.
- Never calculate filler metrics with Whisper normalization or AMI Kaldi GLM.
- Keep spoken filler words; do not add custom Whisper vocabulary tags.
- R2 must use the exact retained-example IDs from R1.
- Report retained hours, sample count, domain mix, and filler prevalence for
  every filter. Hour-match materially different populations.
- Report filler insertion rate whenever beta is greater than one.
- Treat R5 as a 2-layer capacity stress test.
- Use video-level paired cluster bootstrap for VoxMM and meeting-level for AMI.
- Keep faithfulness and readability separate in human ratings.
- Cite Lin 2025 and name Ginjala 2026 and Kordt 2026 in novelty discussion.
- Use “to our knowledge”; never claim the first filler evaluation of a
  distilled Whisper.

## Work protocol

1. Choose a dependency-ready task from `TODO.md`.
2. Define acceptance evidence before implementation.
3. For an experiment, call `scripts/experiment.py start` before execution.
4. Put large outputs in the run's ignored `artifacts/` directory.
5. Finish or fail the run record immediately after execution.
6. Link evidence in the task/research logs.
7. Run relevant tests and `scripts/validate_foundation.py`.

Never delete or rewrite a completed/failed run to make a retry look successful.

## Version control and publication approval

- Never commit, push, open or update a pull request, create a tag or release,
  publish a site, trigger a deployment, or change a remote unless the user
  gives explicit approval for that exact action in the current call.
- A request to edit files, configure a workflow, or prepare a website is not
  permission to commit, push, publish, or deploy it.
- Before any approved version-control or publication action, state exactly
  what command or external change will occur and ask for confirmation.
- Leave completed file changes uncommitted by default and report their status.
- Do not infer approval from earlier calls, general autonomy instructions, or
  the existence of credentials.

## Code and configuration

- Reusable Python belongs under `src/whisper_filler_distill/`.
- Thin executable entry points belong under `scripts/`.
- One run family configuration belongs in `configs/experiments/`.
- Prefer deterministic functions and explicit seeds.
- Store timestamps in UTC and hashes as SHA-256.
- Avoid hidden defaults for scientific choices; put them in configuration.
- Pin external model revisions and the Distil-Whisper commit before training.

## Evidence rules

A report number must trace to a completed run ID, config hash, dataset manifest
hash, metric source hash, and correct clustered evaluation. Terminal text alone
is not report evidence.

Record:

- scientific choices in `docs/research/DECISIONS.md`
- cross-run failures in `docs/research/FAILURES.md`
- literature claims in `docs/research/LITERATURE_LEDGER.md`
- weekly progress in `docs/research/WEEKLY_STATUS.md`

## Data and security

- Never commit raw audio/video, checkpoints, cached logits, credentials, or
  MLflow databases.
- VoxMM metadata access is authorized and private. Source copyright remains
  with original owners.
- Do not redistribute downloaded source media.
- LRS-VoxMM is excluded because disfluent utterances were removed.

## Agent skills

Canonical portable workflows live in `agent-skills/`. Cursor and Claude
adapters are generated copies. Do not edit adapter copies directly.

After changing a skill:

```bash
python scripts/sync_agent_skills.py --write
python scripts/sync_agent_skills.py --check
```

Use the skills when running experiments, comparing results, updating research
progress, or auditing reproducibility.
