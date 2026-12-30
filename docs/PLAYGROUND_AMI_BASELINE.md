# AMI baseline playground

This machine currently has **no GPU** and no `torch`/`transformers` install.
You can still rehearse the metric schema immediately; real AMI transcription
needs a speech stack.

## What I already generated for you

- Environment checks passing (`validate_foundation.py`, 33 tests)
- Local five-video VoxMM WAV pilot under `data/processed/voxmm/pilot/`
- Dev video-level splits under `data/processed/voxmm/splits/`
- Content/verbatim references for the pilot
- Frozen schema-v2 filler lexicon/scorer under `configs/scorer.yaml` and
  `src/whisper_filler_distill/eval/` (alignment matching; accepted D006)

## What you run for the AMI baseline model pass

```bash
source .venv/bin/activate
# install a speech stack first, then:
python scripts/playground_ami_baseline.py --mode dry_run
python scripts/playground_ami_baseline.py --mode whisper --limit 2
```

Dry-run writes:

- `artifacts/playground/ami_baseline/metrics.dry_run.json` (human report)
- `artifacts/playground/ami_baseline/metrics.dry_run.tracking.json` (numeric-only for `experiment.py finish`)

Then register a tracked experiment and finish it with the tracking file:

```bash
python scripts/experiment.py start \
  --run-family B0 \
  --config configs/experiments/B0.yaml \
  --command "python scripts/playground_ami_baseline.py --mode dry_run"

python scripts/experiment.py finish \
  --run-id <RUN_ID> \
  --metrics artifacts/playground/ami_baseline/metrics.dry_run.tracking.json
```

## Why this is a playground

The dry-run proves scoring and tracking glue. It is **not** a scientific AMI
result. The whisper mode is the path that produces the first real baseline
once model dependencies are installed.
