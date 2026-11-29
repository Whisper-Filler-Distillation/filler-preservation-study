# Project task tracker

This tracker follows the frozen implementation order in
`FINAL_PROJECT_GUIDELINE.md`. Update a task only when its acceptance
evidence exists. Do not mark training work complete from memory or terminal
output alone.

Status legend: `[ ]` pending, `[~]` in progress, `[x]` complete, `[!]` blocked.

## Phase 0 — Foundation

- [x] Create data acquisition scripts.
  - Evidence: `scripts/00_download_ami.py`, `scripts/00_prepare_voxmm.py`
- [x] Download the AMI IHM test split.
  - Evidence: `data/raw/ami/download_manifest.json`
- [x] Create onboarding, collaboration, and experiment-tracking foundation.
  - Evidence: `README.md`, `AGENTS.md`, `docs/`, `experiments/`
- [ ] Initialize and verify the Python 3.11 project environment.
  - Acceptance: `python scripts/validate_foundation.py` and `pytest` pass in
    the project environment.

## Phase 1 — Data access and frozen measurement

- [!] Obtain the authorized VoxMM v1.0.x metadata archive.
  - Owner: team
  - Blocker: institutional-email access request
  - Acceptance: archive provenance recorded; do not commit the archive.
- [ ] Run a five-video VoxMM source-audio pilot.
  - Depends on: VoxMM archive, `ffmpeg`, `yt-dlp`
  - Acceptance: `download_report.csv` records every attempt.
- [ ] Run the complete VoxMM source-audio audit.
  - Acceptance: usable-video rate and failed URL list in `data_audit.json`.
- [ ] Freeze video-level train/validation splits from official Dev.
  - Acceptance: deterministic manifests, domain/filler-rate stratification,
    no video overlap, tests that reject utterance-level splitting.
- [ ] Implement content and verbatim reference generation.
  - Acceptance: annotation delimiters stripped; spoken words preserved;
    before/after segment counts recorded.
- [ ] Freeze the filler lexicon and scorer.
  - Acceptance: content WER, verbatim WER, filler P/R/F1, and insertion,
    deletion, substitution rates with unit tests.
- [ ] Prove the normalizer blind spot.
  - Acceptance: tests show Whisper English normalization removes the frozen
    filler list while the custom filler scorer retains it.
- [ ] Audit filler BPE tokenization and normalized weight broadcasting.
  - Acceptance: inventory and tests for whole-word weights over BPE pieces.

## Immediate milestone — AMI baseline

- [ ] Run the AMI baseline end to end using all four canonical skills:
  `track-experiment`, `analyze-experiments`, `update-research-progress`, and
  `audit-reproducibility`.
  - Before execution: define normalized content WER, verbatim WER, filler
    precision/recall/F1, and filler insertion/deletion/substitution rates in
    the tracking schema.
  - Acceptance: one successful immutable run record and one report-ready
    evidence file generated from that run.

## Phase 2 — Model and compute feasibility

- [ ] Pin Python, model revisions, Distil-Whisper commit, and seeds.
  - Acceptance: lockfile and reproducibility manifest.
- [ ] Implement 4-layer and 2-layer student initialization.
  - Acceptance: frozen encoder, maximally spaced decoder mapping, parameter
    counts, forward-pass tests.
- [ ] Run a 200-step memory/throughput pilot.
  - Acceptance: peak VRAM, steps/second, estimated GPU hours, and chosen
    caching strategy recorded as an experiment.
- [ ] Adapt `openai/whisper-small.en` with LoRA and merge adapters.
  - Acceptance: configuration, checkpoint hash, validation metrics.
- [ ] Apply the teacher gate.
  - Gate: validation filler recall must be at least 50%.
  - Fallback: investigate CrisperWhisper licensing and use only if permitted.
- [ ] Cache teacher pseudo-labels and, if feasible, logits.
  - Acceptance: model revision, decoding settings, cache hash, segment count.

## Phase 3 — Filter audit and primary runs

- [ ] Run the H2 normalized-WER filter audit on the actual training pool.
  - Acceptance: filler-matched vs filler-divergent retention, per-type tables,
    video-cluster confidence intervals.
- [ ] Train R1: 4-layer, pseudo-label CE, normalized-WER filter.
  - Acceptance: retained IDs/hours and validation metrics recorded.
- [ ] Train R2: R1 + 0.8 KL.
  - Hard rule: R2 reuses the exact R1 retained IDs.
  - Acceptance: retained-ID hash matches R1.
- [ ] Compare R1 and R2 on validation.
  - Acceptance: content WER and filler metrics with paired uncertainty.

## Phase 4 — Proposed mitigations and baselines

- [ ] Tune and train R3 dual filter on validation only.
  - Acceptance: content and filler-aware criteria frozen; population mix
    logged; retained hours matched when required.
- [ ] Tune and train R4 filler-event weighting on validation only.
  - Candidate beta values: 1, 2, 4.
  - Acceptance: filler insertions reported alongside recall.
- [ ] Train B1 on human verbatim references.
- [ ] Train B3 without the WER filter, hour-matched when possible.
- [ ] Select the validation-best 4-layer recipe.
  - Acceptance: selection rule written before official Test evaluation.
- [ ] Train R5 2-layer capacity stress test.

## Phase 5 — Evaluation and human study

- [ ] Freeze all thresholds, beta, decoding settings, and selected model.
- [ ] Unlock and evaluate official VoxMM Test exactly once.
  - Required evidence: test-unlock decision record and immutable run IDs.
- [ ] Run the AMI lexical-filler check with the custom scorer.
- [ ] Run greedy vs beam and optional filler-prompt decoding controls.
- [ ] Produce video-level paired cluster-bootstrap intervals.
- [ ] Produce per-filler, domain, and speaker filler-rate breakdowns.
- [ ] Select 20–30 stratified clips for blind human rating.
- [ ] Complete two-rater faithfulness, readability, and meaning scores.
- [ ] Report Cohen's kappa; add an LLM judge only after human validation.
- [ ] Measure parameters, serialized size, peak VRAM, latency, and RTF.

## Phase 6 — Delivery

- [ ] Build the live audio-in teacher-versus-student demo.
- [ ] Freeze report-quality result tables and error examples.
- [ ] Complete the 15–20 page report.
- [ ] Complete the 15-minute presentation and Q&A notes.
- [ ] Run the reproducibility audit skill.
- [ ] Verify a clean setup from the documented instructions.
- [ ] Publish permitted code, manifests, scorer, configs, and rating rubric.

## Recurring work

- [ ] Update `docs/research/WEEKLY_STATUS.md` every week.
- [ ] Record every material scientific choice in
  `docs/research/DECISIONS.md`.
- [ ] Record failed runs through `scripts/experiment.py fail`; never erase
  failed evidence.
- [ ] Update `docs/research/LITERATURE_LEDGER.md` when relevant work appears.
- [ ] Keep experiment records and report claims synchronized.
