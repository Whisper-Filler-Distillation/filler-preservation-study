# Current project status

**Date:** 2026-12-30  
**Repo:** [Whisper-Filler-Distillation/filler-preservation-study](https://github.com/Whisper-Filler-Distillation/filler-preservation-study)  
**Official VoxMM Test:** locked. Transcripts and outputs were not inspected.

This note separates three things: work already done on this machine, work
Mehmet Tunahan Düzyol has been doing on GitHub, and the remaining study.

## Why this local checkout looked dirty

GitHub `main` moved when pull request 2 was merged (`e328fed`). This
working tree was still on the older commit `c0635df`, so the IDE compared
local files against that old HEAD.

That has been fixed locally: `main` is now fast-forwarded to `origin/main`.
The scorer-v2 files that already match GitHub (`normalizer.py`, `scorer.py`,
`pyproject.toml`) no longer appear as local edits.

The remaining uncommitted files are earlier local-only work that was never
committed or pushed. They include the IEEE progress-report draft, accepted
local D006 notes, alignment-based filler matching, the scorer-v2 rehearsal
record, and progress-tracker updates. Those files stay uncommitted until
there is explicit approval to commit them.

## What we have done on this machine

Evidence lives in local files. None of the items below is a teacher or
student model result.

### Data and measurement

- Authorized VoxMM v1.0.0 archives inventoried under
  `data/raw/large-dataset/` (`docs/data/VOXMM_INVENTORY.md`).
- Five-video WAV pilot: 5/5 usable
  (`data/processed/voxmm/pilot/data_audit.json`).
- Full Dev usable-audio audit: 247/247 videos, about 101.6 h
  (`data/processed/voxmm/full_audit/data_audit.json`). Official Test IDs
  were counted only (42).
- Frozen video-level Dev split: 220 train / 27 validation
  (`data/processed/voxmm/splits/train_validation_by_video.json`).
- Content and verbatim references for the pilot.
- AMI IHM Test downloaded and a lexical filler inventory built without ASR
  (`data/processed/ami/ihm_test_filler_inventory.json`; about 20.1% of
  segments contain lexicon fillers).
- Whisper filler BPE / weight-broadcast audit
  (`data/processed/tokenization/whisper_small_en_filler_bpe.json`).

### Scorer and tracking

- Locally integrated scorer v2 and accepted D006 on 2026-12-02:
  Whisper `EnglishTextNormalizer` for content WER, canonical filler
  spellings, micro-averaged corpus metrics, undefined 0/0 filler scores.
- Local freeze uses **alignment** filler matching. Count matching remains
  available as a diagnostic. `er`/`erm` map to `uh`/`um`.
- Foundation validation passed and **33** tests passed after the 2026-12-30
  fast-forward.
- Two completed B0 records exist. Both are dry-run schema rehearsals, not
  Whisper AMI model results:
  - `20261129T180714Z-B0-17f86534` (scorer v1, superseded for drafting)
  - `20261202T095214Z-B0-a406411e` (scorer v2, local only, not on GitHub)

### Drafting aids

- IEEE-style progress report framed as data and measurement readiness:
  `docs/paper/IEEE_PROGRESS_REPORT.pdf` and
  `docs/paper/IEEE_PROGRESS_REPORT.html`.
- Evidence snapshot, outline, weekly status, decisions, and failure notes
  under `docs/paper/` and `docs/research/`.

## What landed on GitHub today

| Item | Result |
| --- | --- |
| [PR 2](https://github.com/Whisper-Filler-Distillation/filler-preservation-study/pull/2) Scorer v2 | Merged onto `main` as `e328fed`. GitHub default is still `filler_matching: count`. D006 on `main` is still **proposed**. |
| [Issue 1](https://github.com/Whisper-Filler-Distillation/filler-preservation-study/issues/1) | Closed automatically when PR 2 merged (`Fixes #1`). |
| [PR 3](https://github.com/Whisper-Filler-Distillation/filler-preservation-study/pull/3) Teacher LoRA, student init, manifests, eval | Merged, but GitHub left the base as `fix/scorer-normalization`. The merge commit is `04412fe` on that branch, **not** on `main`. |
| [Issue 4](https://github.com/Whisper-Filler-Distillation/filler-preservation-study/issues/4) | Still open. No approval comment was posted. Official Test stays locked. |

`main` therefore has scorer v2. It does **not** yet have the teacher LoRA
scripts, student initialization, manifests, eval script, or GPU runbook.

## What the teammate is doing

Mehmet opened the GitHub work. There is still **no published training
metric, teacher-gate score, H2 audit table, or new experiment record** on
GitHub. The distill-branch ledger still contains only the old dry-run
`20261129T180714Z-B0-17f86534`.

### Already written as code

On `fix/scorer-normalization` after the PR 3 merge (`04412fe`):

- `scripts/01b_build_segment_manifests.py` and `configs/data.yaml`: Dev
  train/validation segment manifests; official Test IDs refused.
- `src/whisper_filler_distill/models/student.py`: frozen encoder and
  maximally spaced decoder layers (12→4 keeps 0, 3, 7, 11; 12→2 keeps
  0, 11).
- `scripts/02_train_teacher_lora.py` and `configs/teacher_lora.yaml`:
  LoRA train/merge. On this branch the model revision is still `null`.
- `scripts/06_eval.py`: greedy decode with scorer v2 and a 50% filler-recall
  gate flag.
- `docs/GPU_RUNBOOK.md`: Colab / Evren commands. PR 3 reported pytest
  40 passed / 1 skipped and a CPU smoke test with `whisper-tiny.en`.

On `feat/distillation-students` (`2331b0d`, **no pull request**):

- Pseudo-label cache, H2 filter audit, student trainer, and paired
  comparison scripts (`03`–`06b`).
- Teacher revision pinned to
  `openai/whisper-small.en@e8727524f962ee844a7319d92be39ac1bd25655a`.
- Proposed D007: R1/R2 normalized WER ≤ 10%; R3 adds zero filler errors;
  drop R4, R5, B3, AMI, and beam for the 6 January deadline.
- The runbook states that the student GPU steps **have not yet been run**.

### Waiting on a team answer

Issue 4 asks for approval of four freezes and of the one-time official
VoxMM Test:

1. Count-based filler matching, with `er`/`erm` mapped to `uh`/`um`.
2. 10% WER filter for R1/R2, plus zero filler errors for R3.
3. Drop R4, R5, B3, AMI, and beam.
4. Run 14 Test models; main comparison R2 versus R3.

That request is unanswered. Local D006 currently freezes **alignment**
matching, which is not the same as issue 4 point 1. The frozen guideline
still includes R4, R5, B3, AMI, and beam. Official Test must stay locked
until validation freezes the choices and there is recorded evidence for
the teacher gate and the selected recipe.

## What is left

Ordered by dependency. Do not treat code on a branch as a completed run.

### Immediate repository work

1. Put PR 3 onto `main`. It currently lives on `fix/scorer-normalization`.
2. Decide whether local uncommitted progress notes, the IEEE draft, and
   the local D006 alignment freeze should be committed.
3. Reconcile D006: GitHub `main` uses count matching; this checkout uses
   alignment matching; issue 4 asks to freeze count matching.
4. Review `feat/distillation-students` before any merge. It has no PR.

### Science still required before Test

5. Real AMI Whisper baseline (`playground_ami_baseline.py --mode whisper`)
   once torch/transformers are available. Dry-run numbers are not model
   results.
6. Manifest build on the frozen Dev split, with retained hours, counts,
   domain mix, and filler prevalence.
7. 200-step teacher pilot: peak VRAM, steps/second, estimated GPU hours.
   Then full LoRA, merged checkpoint hash, and validation metrics.
8. Teacher gate: validation filler recall at least 50%, recorded as an
   experiment.
9. Cache teacher pseudo-labels. Run the H2 audit on that actual pool.
10. Train R1, then R2 on the **exact same retained IDs**. Compare on
    validation with paired uncertainty.
11. If D007 is accepted: train R3 and B1. If D007 is not accepted, the
    original matrix still includes R4, B3, R5, AMI, and decoding controls.
12. Freeze thresholds, decoding, and the selected model on validation.
13. Unlock official VoxMM Test **once**, with a decision record and
    immutable run IDs. This has not been approved.

### Delivery

14. Video-level paired cluster bootstrap, per-filler / domain / speaker
    tables, and efficiency numbers.
15. Blind human ratings on 20–30 clips; faithfulness separate from
    readability.
16. Live teacher-versus-student demo, 15–20 page report, 15-minute
    presentation.
17. Reproducibility audit and a clean setup check.

## Reporting boundary

Claim-ready today: data access, Dev audio audit, frozen split, scorer v2
on GitHub `main`, and dry-run tracking rehearsals.

Not claim-ready: teacher quality, distillation loss, H2 population
results, official Test numbers, AMI ASR scores, or human ratings.
Do not treat terminal claims of mixed A100/T4 training as evidence until
immutable run records exist.
