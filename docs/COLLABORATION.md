# Collaboration protocol

This protocol applies to teammates, external collaborators, Cursor agents,
Claude Code, and other coding assistants.

## Sources of truth

Use sources in this order:

1. `FINAL_PROJECT_GUIDELINE.md` — frozen scientific plan
2. `README.md` — project entry point and current architecture
3. `TODO.md` — task state and acceptance evidence
4. `AGENTS.md` — implementation and evidence rules
5. Experiment records and research logs

Do not redesign the research question or expand the experiment matrix without
a written decision approved by the team.

## Before starting work

1. Read the relevant source-of-truth files.
2. Choose one task from `TODO.md`.
3. Confirm its dependencies and acceptance evidence.
4. Check whether it touches official VoxMM Test.
5. For an experiment, create a run record before execution.

## Branch and change discipline

- Keep changes focused on one task or one experiment concern.
- Do not commit raw audio, model checkpoints, cached logits, credentials, or
  local MLflow databases.
- Commit small manifests, configs, metrics, and concise evidence records.
- Never modify an existing completed run record to represent a new run.
- Do not silently change a frozen threshold or scorer; create a decision entry
  and a new configuration.

## Experiment handoff

A useful handoff includes:

- run ID and run family
- exact command and config path
- git commit and whether the worktree was dirty
- dataset manifest/hash
- current status
- metrics available so far
- artifact/log paths
- failure category and next action, if applicable
- explicit statement that official Test is locked or unlocked

Use `python scripts/experiment.py status` to summarize the registry.

## Review rules

Reviewers should verify:

- the run answers a declared hypothesis
- compared runs differ only in the intended component
- R1/R2 retained-example identity is preserved
- filters are hour-matched when populations differ
- filler insertions are reported with recall
- uncertainty uses the correct video/meeting cluster
- human ratings keep faithfulness and readability separate
- claims do not exceed the recorded evidence

## Failures and negative results

Failure is evidence when recorded precisely.

- **Infrastructure failure:** environment, storage, network, GPU, dependency
- **Data failure:** missing media, corrupt annotation, split, preprocessing
- **Training failure:** OOM, divergence, checkpoint, numerical issue
- **Evaluation failure:** scorer, alignment, bootstrap, metric mismatch
- **Valid negative result:** completed protocol does not support a hypothesis

Use `scripts/experiment.py fail` for failed execution. Use
`docs/research/FAILURES.md` for cross-run lessons. A valid negative result is
finished research, not a failed run.

## Agent compatibility

- Generic agents begin with `AGENTS.md`.
- Claude Code begins with `CLAUDE.md`, which points to `AGENTS.md`.
- Cursor and Claude project skills are generated from `agent-skills/`.
- The canonical skill files are never edited through generated adapters.

Run the skill synchronizer after changing a canonical skill:

```bash
python scripts/sync_agent_skills.py --write
python scripts/sync_agent_skills.py --check
```

## Weekly maintenance

At least once per week:

1. Update `docs/research/WEEKLY_STATUS.md`.
2. Reconcile `TODO.md` with evidence.
3. Summarize new failures and decisions.
4. Review the literature/claim ledger.
5. Verify the official Test lock.
6. Back up permitted experiment records and code.
