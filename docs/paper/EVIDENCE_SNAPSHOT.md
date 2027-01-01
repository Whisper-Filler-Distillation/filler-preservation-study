# Progress-report evidence snapshot

Generated for drafting support. Every bullet points to local evidence. Do not
promote dry-run metrics as model findings.

## Claim-ready facts

### Project identity
- Title/question: `README.md`, `FINAL_PROJECT_GUIDELINE.md`
- Course/team: AIE640; Mehmet Tunahan Düzyol; Sina Bagherzadeh Khiavi

### Data access and inventory
- Local VoxMM drop: `data/raw/large-dataset/`
- Inventory + hashes: `docs/data/VOXMM_INVENTORY.md`
- Labeling scheme: `docs/data/LABELING_SCHEME.md`
- AMI IHM test present: `data/raw/ami/download_manifest.json`

### Usable-audio status (development only)
- Pilot: 5/5 ok (`data/processed/voxmm/pilot/data_audit.json`)
- Full Dev audit: 247/247 ok; usable-video rate 1.0; ~101.574 h
  (`data/processed/voxmm/full_audit/data_audit.json`)
- Official Test IDs counted only: 42
- Official Test inspected: False

### Splits and references
- Video-level Dev split: 220 train / 27 validation
  (`data/processed/voxmm/splits/train_validation_by_video.json`)
- Pilot references: 1610 segments; 148 with fillers
  (`data/processed/voxmm/pilot/references.jsonl`)

### Measurement stack
- Scorer config: schema v2 `configs/scorer.yaml`
- Scorer/normalizer code: `src/whisper_filler_distill/eval/`
- Normalization/matching decision: accepted D006 in
  `docs/research/DECISIONS.md`
- Primary filler matching: alignment; `er`/`erm` canonicalized to `uh`/`um`
- Blind-spot and Whisper-output tests: `tests/test_scorer_and_splits.py`,
  `tests/test_scorer_whisper_output.py`
- Foundation validation green; 33 tests passing

### Interactive exploration
- Dev-only sample browser: `project-introduction.html#dataset`
- Regenerator: `scripts/build_voxmm_dev_samples.py`
- Embedded sample: 62 Dev utterances (38 filler / 24 clean)

### Experiment tracking rehearsal
- Completed scorer-v2 rehearsal run ID: `20261202T095214Z-B0-a406411e`
- Status: `completed`
- Notes: scorer-v2 schema rehearsal with alignment matching; not a model result
- Metrics source: `artifacts/playground/ami_baseline/metrics.dry_run.tracking.json`
- Interpretation: schema/scorer rehearsal only — **not** a Whisper AMI model result
- Superseded provenance: `20261129T180714Z-B0-17f86534` used scorer v1
- Generated index: `docs/research/REPORT_EVIDENCE.generated.md`

### Website / collaboration
- Pages workflow: `.github/workflows/pages.yml`
- Publication-approval rule: `.cursor/rules/require-publication-approval.mdc`, `AGENTS.md`
- Paper outline: `docs/paper/PROGRESS_REPORT_OUTLINE.md`

### AMI transcript inventory (no ASR)
- File: `data/processed/ami/ihm_test_filler_inventory.json`
- 12643 IHM test rows; ~20.1% segments contain lexicon fillers
- Dominant surface fillers: uh, um, hmm, mm
- This is corpus characterization, not a model baseline

### Filler BPE inventory
- File: `data/processed/tokenization/whisper_small_en_filler_bpe.json`
- Model tokenizer: `openai/whisper-small.en`
- Multi-piece fillers (e.g. `umm`→2 pieces) get uniform broadcast weights

## Explicitly not claim-ready yet
- Teacher LoRA / student distillation results
- Real AMI Whisper baseline (needs torch/transformers)
- Official VoxMM Test evaluation
- Human ratings / bootstrap intervals

## Suggested progress-report framing
Write this as infrastructure + data + measurement readiness, with one tracked
dry-run rehearsal and a clear next step to a real AMI baseline once the speech
stack is installed.
