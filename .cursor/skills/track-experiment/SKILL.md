---
name: track-experiment
description: Starts, monitors, completes, or fails reproducible research experiments while preserving commands, configuration, data, environment, metrics, and failure evidence. Use when running training, evaluation, ablation, benchmark, pilot, or data-processing experiments.
---

# Track Experiment

## Goal

Make every execution reproducible and every failure useful. Never run first and
document later.

## Workflow

1. Read the project's agent instructions and experiment-tracking guide.
2. Identify the question, run family, control, and intended single difference.
3. Confirm dependencies and acceptance evidence.
4. Confirm test data remains locked unless an approved decision unlocks it.
5. Freeze or select the config and dataset manifests.
6. Start the run through the project tracker before executing the command.
7. Preserve stdout/stderr and large artifacts in the assigned artifact path.
8. Complete the record with numeric metrics, or fail it with category/reason.
9. Link the run ID from the task or research-status record.

## Preflight

Verify:

- exact command and config exist
- seed is explicit
- data manifest and model revision are recorded
- comparison run is known
- only the intended factor changes
- disk/GPU prerequisites are measured rather than assumed
- official test lock is respected

If a prerequisite fails, record an infrastructure/data failure when a run
already exists. Otherwise stop before creating a scientific run.

## Execution rules

- Never overwrite a completed or failed run.
- A retry gets a new run ID and links to the failed predecessor.
- Never delete a failure to clean the dashboard.
- Keep checkpoints/logs out of git; keep concise records and manifests in git.
- Do not change thresholds after seeing official test results.
- Treat a completed negative scientific result as completed, not failed.

## Project adapter

When `scripts/experiment.py` exists, use:

```bash
python scripts/experiment.py start \
  --run-family RUN_FAMILY \
  --config CONFIG \
  --manifest DATA_MANIFEST \
  --command "EXACT COMMAND"
```

Then call `finish` with a numeric metrics JSON or `fail` with a supported
category. Read [project-reference.md](project-reference.md) for this project's
special controls.

## Output

Report:

- run ID and status
- config/data hashes
- command and artifact path
- metrics or failure category/reason
- comparison validity
- next evidence-backed action
