# End-to-end project walkthrough

This walkthrough uses synthetic metrics to verify infrastructure. It does not
train a model or inspect official VoxMM Test.

## 1. Enter and install

```bash
cd /path/to/aie640
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.lock
python -m pip install -e . --no-deps
```

Validate:

```bash
python scripts/validate_foundation.py
pytest
```

## 2. Check data

AMI IHM Test is already present in the original workspace. On a fresh clone:

```bash
python scripts/00_download_ami.py
python scripts/00_download_ami.py --download
```

For VoxMM, request the private metadata archive first, then:

```bash
python scripts/00_prepare_voxmm.py \
  --archive /path/to/authorized/VoxMM.zip
```

Do not proceed to model training until the source-audio audit, video split,
references, and frozen scorer are complete.

## 3. Start MLflow

```bash
mlflow server \
  --backend-store-uri sqlite:///artifacts/mlflow/mlflow.db \
  --default-artifact-root ./artifacts/mlflow/artifacts \
  --host 127.0.0.1 \
  --port 5000
```

The UI is at <http://127.0.0.1:5000>. Local JSON records work even if this
server is unavailable.

## 4. Exercise a successful synthetic run

In another terminal:

```bash
source .venv/bin/activate

python scripts/experiment.py start \
  --run-family R1 \
  --config configs/experiments/R1.yaml \
  --manifest data/raw/ami/download_manifest.json \
  --command "python -c 'print(\"synthetic success\")'" \
  --notes "Infrastructure test only"
```

Copy the printed run ID:

```bash
python -c 'print("synthetic success")'

python scripts/experiment.py finish \
  --run-id <RUN_ID> \
  --metrics examples/metrics.success.json \
  --notes "Synthetic metrics; never use in the scientific report"
```

## 5. Exercise a failed synthetic run

```bash
python scripts/experiment.py start \
  --run-family R4 \
  --config configs/experiments/R4.yaml \
  --command "python -c 'raise RuntimeError(\"synthetic OOM\")'" \
  --notes "Infrastructure test only"
```

Run the command, then preserve the failure:

```bash
python -c 'raise RuntimeError("synthetic OOM")'

python scripts/experiment.py fail \
  --run-id <RUN_ID> \
  --category training \
  --reason "Synthetic OOM used to verify failure recording"
```

Do not create these synthetic records in the shared scientific registry unless
they are clearly labeled. The automated test suite runs equivalent lifecycles
in temporary directories.

## 6. Inspect and compare

```bash
python scripts/experiment.py status
python scripts/experiment.py compare --run-family R1
```

Verify:

- JSON record exists under `experiments/records/`
- ledger row exists in `experiments/ledger.csv`
- ignored artifact directory exists under `artifacts/runs/`
- MLflow contains the run when installed
- failure remains visible rather than deleted

## 7. Generate report evidence

```bash
python scripts/build_report_evidence.py \
  --output docs/research/REPORT_EVIDENCE.generated.md
```

Only real completed scientific runs may support report claims. Synthetic
records are infrastructure evidence only.

## 8. Update research progress

Use the `update-research-progress` skill or manually reconcile:

- `TODO.md`
- `docs/research/WEEKLY_STATUS.md`
- `docs/research/DECISIONS.md`
- `docs/research/FAILURES.md`
- `docs/research/LITERATURE_LEDGER.md`

Always include run IDs and preserve the official-Test lock status.

## 9. Handoff

Provide the next collaborator:

1. task and acceptance evidence
2. run IDs and statuses
3. config/data hashes
4. artifact paths
5. blockers and owner
6. decisions/failures added
7. official-Test lock state
