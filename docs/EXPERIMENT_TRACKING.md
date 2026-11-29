# Experiment tracking

The tracking system is deliberately local-first. JSON records and the CSV
ledger remain readable without MLflow; MLflow adds visualization and filtering.

## Evidence layers

1. **Configuration:** `configs/experiments/<family>.yaml`
2. **Tracked record:** `experiments/records/<run_id>.json`
3. **Tracked index:** `experiments/ledger.csv`
4. **Ignored runtime artifacts:** `artifacts/runs/<run_id>/`
5. **Optional MLflow mirror:** `artifacts/mlflow/`

The JSON record is authoritative. The ledger is rebuilt from records after
every transition.

## Run lifecycle

```text
start -> running -> finish -> completed
                 -> fail   -> failed
```

Completed and failed records are immutable. A retry is a new run with a new
ID. This preserves the history needed for a scientific report.

## Record contents

Every record includes:

- schema version and immutable run ID
- run family (B0–B3 or R1–R5)
- status and UTC timestamps
- exact command
- random seed
- configuration path and SHA-256 hash
- dataset manifest paths and SHA-256 hashes
- git commit, dirty state, status hash, and diff hash
- Python/platform/GPU snapshot
- ignored artifact directory
- numeric metrics and source hash
- failure category/reason when applicable
- MLflow run ID or fallback error

## Commands

Start:

```bash
python scripts/experiment.py start \
  --run-family R2 \
  --config configs/experiments/R2.yaml \
  --manifest data/raw/ami/download_manifest.json \
  --command "python scripts/05_train_student.py --run R2"
```

Finish:

```bash
python scripts/experiment.py finish \
  --run-id <RUN_ID> \
  --metrics path/to/metrics.json \
  --notes "Validation evaluation"
```

Metrics JSON may be nested but every leaf must be numeric:

```json
{
  "content": {"wer": 10.2},
  "filler": {"precision": 0.71, "recall": 0.64, "f1": 0.67},
  "efficiency": {"rtf": 0.18}
}
```

Nested names become `content.wer`, `filler.recall`, and so on.

Fail:

```bash
python scripts/experiment.py fail \
  --run-id <RUN_ID> \
  --category training \
  --reason "NaN loss at step 420 after two reproducible attempts"
```

Allowed categories: `infrastructure`, `data`, `training`, `evaluation`, and
`cancelled`. A valid negative scientific result is completed, not failed.

List and compare:

```bash
python scripts/experiment.py status
python scripts/experiment.py status --json
python scripts/experiment.py compare --run-family R2
python scripts/experiment.py compare --run-id <A> --run-id <B>
```

## Matching requirements

- R2 must have the same retained-example ID hash as R1.
- Filter comparisons must record retained hours, sample count, domain mix, and
  filler prevalence.
- If populations differ materially, use hour-matched comparisons.
- R4 must report filler insertion rate with recall.
- R5 is a capacity stress test, not an equal 4-layer competitor.
- Validation chooses thresholds and beta. Official Test never does.

## MLflow behavior

When MLflow is installed, the CLI creates or updates a local experiment named
`whisper-filler-distill`. The default tracking store is:

```text
sqlite:///artifacts/mlflow/mlflow.db
```

Set `MLFLOW_TRACKING_URI` to use a shared server. If MLflow is unavailable or
fails, the local record still succeeds and records the MLflow error.

## Report evidence

Do not copy a number into the report unless it can be traced to:

1. a completed run ID,
2. a config hash,
3. a dataset manifest hash,
4. a metrics source hash, and
5. the correct clustered evaluation protocol.

Use the `analyze-experiments` and `audit-reproducibility` agent skills before
freezing report tables.
