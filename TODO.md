# Project task tracker

This tracker follows the frozen implementation order in
`FINAL_PROJECT_GUIDELINE.md`. Update a task only when its acceptance
evidence exists. Do not mark training work complete from memory or terminal
output alone.

Status legend: `[ ]` pending, `[~]` in progress, `[x]` complete, `[!]` blocked.

## Remaining before the deadline (6 January 2027, 23:59)

Needs both team members:

- [ ] Each rates the same 24 clips without seeing the other's scores
      (`notebooks/06_human_rating.ipynb`), then run its last section for kappa.
      Rules: `docs/rating_rubric.md`.
- [ ] Confirm D007-D009 in writing (issue #4); then set them to accepted.
- [ ] Confirm that the Test scores printed on 2026-12-31 influenced no later choice.
- [ ] Record the presentation video with the live demo (`presentation.mp4`).

Can be done by one person:

- [ ] Add the JSON run records of the Colab runs to `experiments/records/`.
      Phase 2-5 boxes stay open until these records are linked; the scores are in
      `docs/research/RESULTS.md`.
- [ ] Finish the report: human ratings, course-concept background, checks of the
      literature claims, 15-20 pages (now 9).
- [ ] Run the reproducibility audit once the records are in.
- [ ] Test the demo with a real microphone.
- [ ] Build and submit the zip: `paper.pdf`, `code/`, `slides.pdf`,
      `presentation.mp4`, at most 200 MB, no VoxMM data and no model weights.

## Phase 0 — Foundation

- [x] Create data acquisition scripts.
  - Evidence: `scripts/00_download_ami.py`, `scripts/00_prepare_voxmm.py`
- [x] Download the AMI IHM test split.
  - Evidence: `data/raw/ami/download_manifest.json`
- [x] Create onboarding, collaboration, and experiment-tracking foundation.
  - Evidence: `README.md`, `AGENTS.md`, `docs/`, `experiments/`
- [x] Initialize and verify the Python 3.11 project environment.
  - Evidence: `python scripts/validate_foundation.py` and `pytest` pass in
    `.venv` (33 tests).

## Phase 1 — Data access and frozen measurement

- [x] Obtain the authorized VoxMM v1.0.x metadata archive.
  - Evidence: `data/raw/large-dataset/` archives and
    `docs/data/VOXMM_INVENTORY.md` (hashes, Dev/Test ID counts).
  - Note: official Test transcripts remain unread.
- [x] Run a five-video VoxMM source-audio pilot.
  - Evidence: local WAV extract from `vmm_wav.zip` (no yt-dlp needed);
    `data/processed/voxmm/pilot/download_report.csv` and
    `data/processed/voxmm/pilot/data_audit.json` (5/5 ok).
- [x] Run the complete VoxMM source-audio audit.
  - Evidence: Dev-only local WAV audit
    `data/processed/voxmm/full_audit/data_audit.json`
    (247/247 ok, usable-video rate 1.0; Test IDs counted only).
- [x] Freeze video-level train/validation splits from official Dev.
  - Evidence: `data/processed/voxmm/splits/train_validation_by_video.json`
    (220/27), `src/whisper_filler_distill/data/splits.py`, tests rejecting
    utterance-level splitting.
- [x] Implement content and verbatim reference generation.
  - Evidence: `src/whisper_filler_distill/data/references.py` and pilot
    `data/processed/voxmm/pilot/references.jsonl` (1610 segments).
- [x] Freeze the filler lexicon and scorer.
  - Evidence: schema-v2 `configs/scorer.yaml`, accepted decision D006,
    `src/whisper_filler_distill/eval/`, and unit tests. Primary filler matching
    is alignment-based; `er`/`erm` are canonicalized to `uh`/`um`.
- [x] Prove the normalizer blind spot.
  - Evidence: `tests/test_scorer_and_splits.py` and
    `tests/test_scorer_whisper_output.py` exercise the standard Whisper
    normalizer on punctuated, cased output while filler recall remains separate.
- [x] Audit filler BPE tokenization and normalized weight broadcasting.
  - Evidence: `data/processed/tokenization/whisper_small_en_filler_bpe.json`
    and `src/whisper_filler_distill/tokenize/weight_broadcast.py` with unit test.

## Immediate milestone — AMI baseline

- [x] Build AMI IHM test lexical filler inventory (no ASR).
  - Evidence: `data/processed/ami/ihm_test_filler_inventory.json`
    (12643 rows; filler-bearing segment rate ~0.201).

- [~] Run the AMI baseline end to end using all four canonical skills:
  `track-experiment`, `analyze-experiments`, `update-research-progress`, and
  `audit-reproducibility`.
  - Done so far: metric schema defined; playground dry-run metrics;
    scorer-v2 rehearsal run `20261202T095214Z-B0-a406411e` completed;
    `docs/research/REPORT_EVIDENCE.generated.md` regenerated.
  - Superseded rehearsal: `20261129T180714Z-B0-17f86534` used scorer v1.
  - Still required: real Whisper AMI ASR pass (`--mode whisper`) once torch
    is installed. Dry-run metrics are schema rehearsal only.
  - Acceptance: one successful immutable ASR run record and one report-ready
    evidence file from that model run.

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
- [x] Train B1 on human verbatim references.
- [ ] Train B3 without the WER filter, hour-matched when possible.
- [ ] Select the validation-best 4-layer recipe.
  - Acceptance: selection rule written before official Test evaluation.
- [x] Train R5 2-layer capacity stress test.

## Phase 5 — Evaluation and human study

- [ ] Freeze all thresholds, beta, decoding settings, and selected model.
- [ ] Unlock and evaluate official VoxMM Test exactly once.
  - Required evidence: test-unlock decision record and immutable run IDs.
- [x] Run the AMI lexical-filler check with the custom scorer.
- [x] Run greedy vs beam and optional filler-prompt decoding controls.
- [x] Produce video-level paired cluster-bootstrap intervals.
- [x] Produce per-filler, domain, and speaker filler-rate breakdowns.
  - Evidence: `docs/research/RESULTS.md`, `notebooks/05_speed_breakdown.ipynb`.
- [ ] Select 20–30 stratified clips for blind human rating.
- [ ] Complete two-rater faithfulness, readability, and meaning scores.
- [ ] Report Cohen's kappa; add an LLM judge only after human validation.
- [x] Measure parameters, serialized size, peak VRAM, latency, and RTF.

## Phase 6 — Delivery

- [x] Generate an IEEE-style progress report draft from current evidence.
  - Evidence: `docs/paper/IEEE_PROGRESS_REPORT.pdf` and editable
    `docs/paper/IEEE_PROGRESS_REPORT.html`.
  - Scope: data and measurement readiness only; no model-result claims.
- [x] Build the live audio-in teacher-versus-student demo.
  - Evidence: `scripts/08_demo.py`, run on CPU with the trained teacher and R3 student
    (seed 640). On five AMI clips both transcripts match the stored Colab outputs.
  - Not yet tested: microphone input.
- [ ] Freeze report-quality result tables and error examples.
- [ ] Complete the 15–20 page report.
- [ ] Complete the 15-minute presentation and Q&A notes.
- [ ] Run the reproducibility audit skill.
- [x] Verify a clean setup from the documented instructions.
  - Evidence: on 2027-01-02 a fresh clone with `requirements.lock` passed
    `scripts/validate_foundation.py` and `pytest` on Windows, Python 3.11.
- [ ] Publish permitted code, manifests, scorer, configs, and rating rubric.

## Recurring work

- [x] Update `docs/research/WEEKLY_STATUS.md` for the current readiness push.
  - Evidence: evening/readiness entries in `docs/research/WEEKLY_STATUS.md`.
- [x] Record material scientific choices for local VoxMM drop location.
  - Evidence: D005 in `docs/research/DECISIONS.md`.
- [x] Record cross-run lessons from tracking/AMI Hub failures.
  - Evidence: F003–F005 in `docs/research/FAILURES.md`.
- [ ] Update `docs/research/LITERATURE_LEDGER.md` when relevant work appears.
- [x] Keep experiment records and report claims synchronized for the dry-run
  rehearsal.
  - Evidence: `experiments/records/20261202T095214Z-B0-a406411e.json` and
    `docs/research/REPORT_EVIDENCE.generated.md`.
