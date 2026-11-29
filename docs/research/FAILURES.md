# Cross-run failure and lesson log

Individual execution failures belong in immutable experiment records. This
file captures lessons that apply to more than one run.

## F001 — System Python rejects direct package installation

- **Date:** 2026-11-29
- **Category:** infrastructure
- **Context:** Foundation lockfile generation
- **Observed:** Ubuntu's externally managed Python rejected `pip install
  --user` under PEP 668.
- **Resolution:** Resolve tools in an isolated temporary virtual environment.
- **Reusable lesson:** Project instructions must always create/activate a
  virtual environment before installing dependencies. Do not use
  `--break-system-packages`.
- **Affected scientific runs:** none

## F002 — No visible local NVIDIA toolchain

- **Date:** 2026-11-29
- **Category:** infrastructure
- **Context:** Foundation preflight
- **Observed:** `nvidia-smi` was unavailable on the current workstation.
- **Resolution:** Keep documentation/data work local; run GPU preflight and
  the 200-step pilot on the selected training machine before fixing training
  hyperparameters.
- **Reusable lesson:** Never infer available GPU/VRAM from proposal plans.
- **Affected scientific runs:** none


## F003 — Playground metrics JSON rejected by experiment finish

- **Date:** 2026-11-29
- **Category:** evaluation
- **Context:** AMI playground dry-run → `experiment.py finish`
- **Observed:** Finishing with `metrics.dry_run.json` failed because
  `load_metrics()` requires every flattened leaf to be numeric. Exact error:
  `TrackingError: Metric 'created_at_utc' must be numeric, got
  '2026-11-29T18:05:36.871445+00:00'`.
- **Cause:** Human report JSON mixed timestamps/notes with metrics.
- **Resolution:** Emit companion `*.tracking.json` with numeric metrics only.
  Also fixed a transient
  `SyntaxError: f-string expression part cannot include a backslash` while
  editing the finish-example string.
- **Reusable lesson:** Separate human reports from tracking metrics files.
- **Affected scientific runs:** none (blocked finish until fixed)

## F004 — AMI Hugging Face dry-run blocked by proxy

- **Date:** 2026-11-29
- **Category:** infrastructure
- **Context:** `python scripts/00_download_ami.py`
- **Observed:** Hub dry-run failed with:
  `httpcore2.ProxyError: 403 Forbidden` → `httpx2.ProxyError: 403 Forbidden`.
- **Cause:** Network/proxy denial to Hugging Face from this environment.
- **Resolution:** Continue using already-downloaded AMI IHM test shards;
  script now prints an explicit continue-without-redownload message.
- **Reusable lesson:** Failed Hub dry-run ≠ missing local AMI data.
- **Affected scientific runs:** none

## F005 — Whisper AMI mode unavailable without speech stack

- **Date:** 2026-11-29
- **Category:** infrastructure
- **Context:** `python scripts/playground_ami_baseline.py --mode whisper`
- **Observed:** Clean abort:
  `torch/transformers are not installed. Install a speech stack...`
- **Cause:** No GPU and no torch/transformers in `.venv`.
- **Resolution:** Keep dry-run for schema rehearsal; defer real AMI ASR
  baseline until speech stack is installed.
- **Reusable lesson:** Progress reports must label dry-run metrics as
  non-model evidence.
- **Affected scientific runs:** none

## Entry template

```markdown
## FNNN — Short title

- **Date:** YYYY-MM-DD
- **Category:** infrastructure | data | training | evaluation
- **Context:** Run IDs or task
- **Observed:** Reproducible facts
- **Cause:** Evidence-backed cause, or unknown
- **Resolution:** What changed
- **Reusable lesson:** Prevention or diagnostic
- **Affected scientific runs:** IDs or none
```

Do not classify a completed experiment that contradicts a hypothesis as a
failure. Record it as a valid negative result.
