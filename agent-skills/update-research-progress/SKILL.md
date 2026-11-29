---
name: update-research-progress
description: Reconciles research tasks, run evidence, decisions, failures, literature, and weekly status without inflating progress. Use when preparing project updates, handoffs, check-ins, reports, or updating research documentation.
---

# Update Research Progress

## Goal

Make current state obvious to a teammate who was absent. Progress is based on
evidence, not activity or intention.

## Workflow

1. Read the task tracker and experiment registry.
2. Identify new completed, failed, running, and blocked work.
3. Verify acceptance evidence before marking tasks complete.
4. Update the weekly status with run IDs and file links.
5. Append material choices to the decision log.
6. Add reusable cross-run lessons to the failure log.
7. Update literature claims only from verified sources.
8. State the test-lock status and next dependency-aware actions.

## Classification

- **Completed:** acceptance evidence exists.
- **Running:** an active run/task exists with a current record.
- **Blocked:** a named external dependency prevents progress.
- **Failed execution:** recorded with category and cause.
- **Negative result:** protocol completed; hypothesis unsupported.

Do not convert a failed execution into a negative scientific result.

## Update format

Include:

- date range
- completed work with evidence
- measured results with uncertainty
- failures and lessons
- decisions
- blockers with owners
- next actions
- official-test lock state

## Guardrails

- Never rewrite previous weekly updates to match later knowledge.
- Never mark “model trained” complete from terminal output alone.
- Never copy metrics without run IDs.
- Never hide an unresolved data or evaluation failure.
- Keep claims consistent with the literature ledger.

Read [project-reference.md](project-reference.md) for this project's milestones
and report constraints.
