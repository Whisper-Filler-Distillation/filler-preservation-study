# Project setup walkthrough

This guide covers a fresh local setup. It does not download licensed VoxMM
metadata or start expensive training.

## 1. System requirements

- Linux or macOS
- Git
- Python 3.11 (recommended)
- `ffmpeg` for audio extraction
- Sufficient disk space:
  - AMI IHM test: about 1.3 GB
  - Complete AMI IHM: about 15–16 GB
  - VoxMM source audio: variable because source videos may be unavailable
- NVIDIA GPU with a working driver for later training (T4 or better target)

Check the basics:

```bash
git --version
python3.11 --version
ffmpeg -version
nvidia-smi
```

The current workstation did not expose `nvidia-smi` when this foundation was
created. GPU training must therefore run only after a separate preflight on
the actual training machine.

## 2. Create the environment

From the project directory:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.lock
python -m pip install -e . --no-deps
```

The initial environment installs experiment tracking and development tools.
PyTorch, Transformers, PEFT, and the pinned Distil-Whisper revision belong to
the later model implementation and must be locked after the GPU pilot.

## 3. Validate the foundation

```bash
python scripts/validate_foundation.py
pytest
```

Both commands must pass before changing experiment records.

## 4. Acquire data

Read [../DATA_DOWNLOAD.md](../DATA_DOWNLOAD.md) before downloading anything.

### AMI

Preview selected files and sizes:

```bash
python scripts/00_download_ami.py
```

Download the default IHM test split:

```bash
python scripts/00_download_ami.py --download
```

The current workspace already contains this split. The downloader is
restart-safe.

### VoxMM

1. Request authorized access using an institutional email.
2. Save the private archive outside version control.
3. Extract and audit:

```bash
python scripts/00_prepare_voxmm.py \
  --archive /path/to/authorized/VoxMM.zip
```

4. After confirming source-media terms, run a small audio pilot:

```bash
python scripts/00_prepare_voxmm.py \
  --download-audio \
  --acknowledge-source-rights \
  --limit 5
```

5. Inspect `download_report.csv` before processing the complete corpus.

## 5. Start experiment tracking

Create the ignored artifact directories:

```bash
mkdir -p artifacts/mlflow/artifacts artifacts/logs artifacts/checkpoints
```

Start MLflow:

```bash
mlflow server \
  --backend-store-uri sqlite:///artifacts/mlflow/mlflow.db \
  --default-artifact-root ./artifacts/mlflow/artifacts \
  --host 127.0.0.1 \
  --port 5000
```

Open <http://127.0.0.1:5000>. The experiment CLI also works when the MLflow
package or server is unavailable; tracked local records remain the source of
truth.

Optionally set a remote tracking URI:

```bash
export MLFLOW_TRACKING_URI=http://your-mlflow-host:5000
```

Do not put credentials in tracked files.

## 6. Record a run

Prepare a config under `configs/experiments/`, then:

```bash
python scripts/experiment.py start \
  --run-family R1 \
  --config configs/experiments/R1.yaml \
  --command "python scripts/05_train_student.py --run R1"
```

The command prints an immutable run ID. It creates:

- a tracked record in `experiments/records/`
- a row in `experiments/ledger.csv`
- an ignored run directory under `artifacts/runs/`
- an MLflow run when MLflow is installed

Finish:

```bash
python scripts/experiment.py finish \
  --run-id <RUN_ID> \
  --metrics path/to/metrics.json \
  --notes "Validation-only result"
```

Fail:

```bash
python scripts/experiment.py fail \
  --run-id <RUN_ID> \
  --category training \
  --reason "Loss diverged after step 420"
```

Never delete failed records. They prevent duplicated work and support the
report's limitations/challenges section.

## 7. Collaboration checklist

Before handing work to another person or agent:

1. Commit code/config changes or record that the worktree is dirty.
2. Update the run record or failure record.
3. Link acceptance evidence from `TODO.md`.
4. Record material scientific decisions.
5. State whether official Test remains locked.

See [COLLABORATION.md](COLLABORATION.md) for the full protocol.
