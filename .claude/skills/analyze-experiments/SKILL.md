---
name: analyze-experiments
description: Compares recorded research experiments, checks matched controls and uncertainty, identifies supported conclusions, and generates evidence-linked result summaries. Use when analyzing runs, ablations, baselines, metrics, errors, or report tables.
---

# Analyze Experiments

## Goal

Turn completed run evidence into bounded conclusions without cherry-picking,
test leakage, or unsupported causal language.

## Workflow

1. Select completed run IDs before inspecting favorable examples.
2. Verify config hashes, data manifests, seeds, and intended single difference.
3. Check sample/hour matching and required paired identity constraints.
4. Confirm scorer version and cluster unit.
5. Compare primary metrics, trade-offs, uncertainty, and efficiency.
6. Inspect required per-type/domain/error breakdowns.
7. Separate observation, interpretation, and limitation.
8. Link every reported number to a run ID and metrics source.

## Comparison checklist

- Are treatment and control evaluated on the same utterances?
- Did only the declared component change?
- Were choices tuned on validation rather than test?
- Are confidence intervals paired and clustered correctly?
- Are insertions reported with recall?
- Is a small difference distinguishable from uncertainty?
- Are failed runs excluded transparently rather than silently?
- Does efficiency include size, memory, and runtime?

## Interpretation language

Use:

- “The measured difference was …”
- “The interval includes/excludes zero …”
- “This supports/does not support HN under this setup …”
- “A remaining confound is …”

Avoid:

- “proves”
- “always”
- “state of the art” without a fair benchmark
- “no prior work” without a documented search
- causal claims from unmatched populations

## Output

Produce:

1. compared run IDs and validity checks
2. compact metric deltas with uncertainty
3. trade-offs and error breakdowns
4. supported hypothesis verdict
5. limitations and next test
6. evidence paths suitable for the report

Read [project-reference.md](project-reference.md) before analyzing this
project's runs.
