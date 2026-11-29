---
name: audit-reproducibility
description: Audits a research project or result for reproducible setup, data provenance, configuration, code revision, metrics, artifacts, claims, and test discipline. Use before reports, submissions, demos, releases, or collaborator handoffs.
---

# Audit Reproducibility

## Goal

Determine whether another qualified person can recreate the claimed result
without relying on private memory or an unrecorded terminal session.

## Audit workflow

1. Select the claim, table, model, or release being audited.
2. Trace each number to completed run records.
3. Verify code commit/dirty state, config hash, seed, and exact command.
4. Verify data provenance, split manifest, preprocessing, and scorer revision.
5. Verify artifact existence and permitted access.
6. Re-run lightweight validators and tests.
7. Check statistical protocol and comparison matching.
8. Reconcile claims with literature and limitations.
9. Issue a pass, conditional pass, or fail receipt with concrete gaps.

## Required evidence

- setup instructions and pinned environment
- dataset access instructions and immutable manifests/hashes
- split and retained-example manifests
- model/repository revisions
- run-family configuration and seed
- complete/failed run history
- numeric metric sources
- clustered uncertainty output
- human-rating rubric/raw scores when used
- artifact and demo instructions

## Receipt format

```text
Scope:
Verdict: pass | conditional pass | fail
Verified:
- ...
Missing or inconsistent:
- ...
Claim impact:
- ...
Required actions:
1. ...
```

## Rules

- Do not accept screenshots as the sole metric source.
- Do not accept an uncommitted claim without recorded dirty-state evidence.
- Do not regenerate missing evidence and pretend it existed at run time.
- Distinguish unavailable licensed data from undocumented data.
- A reproducible negative result can pass.

Read [project-reference.md](project-reference.md) for this project's final
audit gates.
