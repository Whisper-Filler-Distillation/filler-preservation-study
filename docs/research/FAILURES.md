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
