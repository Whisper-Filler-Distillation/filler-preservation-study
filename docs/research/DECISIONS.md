# Research decision log

Record choices that affect scientific interpretation, reproducibility, scope,
data, or infrastructure. Append entries; do not rewrite old decisions when a
choice changes. Supersede them with a new ID.

## D001 — Frozen research identity

- **Date:** 2026-11-29
- **Status:** accepted
- **Decision:** Implement the controlled ASR distillation study in
  `FINAL_PROJECT_GUIDELINE.md`; do not replace it with a chatbot or RAG topic.
- **Reason:** The submitted proposal and course requirements define the
  research question, experiment matrix, and deliverables.
- **Consequences:** New factors require an explicit later decision and cannot
  expand the frozen B0–B3/R1–R5 matrix by default.

## D002 — Local-first experiment evidence with MLflow

- **Date:** 2026-11-29
- **Status:** accepted
- **Decision:** Store authoritative run evidence as tracked JSON/CSV and mirror
  to local MLflow when available.
- **Reason:** Colleagues and agents must be able to understand runs without a
  hosted account or live tracking server.
- **Consequences:** MLflow failure does not invalidate local recording; large
  MLflow state and artifacts remain ignored.

## D003 — Cross-agent project contract

- **Date:** 2026-11-29
- **Status:** accepted
- **Decision:** Use `AGENTS.md` as the generic contract, `CLAUDE.md` as the
  Claude entry point, and canonical portable skills under `agent-skills/`.
- **Reason:** Cursor-only instructions would not satisfy collaboration with
  Claude Code and other agents.
- **Consequences:** Generated adapter copies must be synchronized and checked.

## D004 — Current data state

- **Date:** 2026-11-29
- **Status:** accepted
- **Decision:** Download only AMI IHM Test for the initial secondary check.
  Keep AMI train/validation conditional on the VoxMM fallback.
- **Reason:** Complete IHM is about 15–16 GB and is not required while VoxMM
  remains the intended primary corpus.
- **Consequences:** VoxMM access and usable-source-media audit are the active
  data blocker. Official VoxMM Test remains locked.

## D005 — Local VoxMM archive drop location

- **Date:** 2026-11-29
- **Status:** accepted
- **Decision:** Treat `data/raw/large-dataset/` as the current authorized
  VoxMM v1.0.0 drop location for metadata, WAV, face tracks, splits, and the
  interjection list. Keep archives ignored by git. Do not inspect official
  Test transcripts until validation freezes thresholds and beta.
- **Reason:** The authorized archives are present locally; continuing to
  describe VoxMM as an access blocker would misstate project status.
- **Alternatives considered:** Mass-extract WAVs into `data/raw/voxmm/`
  immediately; rejected until a controlled prepare/extract and usable-audio
  pilot are recorded.
- **Consequences:** Remaining data work is prepare/extract, usable-audio
  audit, frozen splits, and the scorer—not requesting access. Inventory and
  labeling docs under `docs/data/` are required reading.
- **Supersedes:** the “VoxMM access blocked” consequence of D004.

## D006 — Scorer v2: Whisper normalizer and canonical filler spellings

- **Date:** 2026-11-30
- **Accepted:** 2026-12-02
- **Status:** accepted
- **Decision:** Content WER uses Whisper's `EnglishTextNormalizer`
  (`whisper-normalizer` package). Verbatim WER and filler metrics use the same
  normalizer with filler deletion and the `mhm -> hmm` spelling entry
  disabled. Before normalization, filler spellings are mapped to one type and
  hyphenated forms are joined (`mm-hmm` -> `mhm`, `uh-huh` -> `uhhuh`); both
  maps live in `configs/scorer.yaml` (`schema_version: 2`). Corpus metrics are
  micro-averaged from summed counts; 0/0 filler metrics are undefined, not 0.
- **Reason:** On Whisper-style output the v1 scorer counted punctuation as
  words (verbatim WER 1.20 for a correct transcript), split `Mm-hmm` into two
  fillers, scored `umm`/`Um` as different types, and used a simplified
  normalizer that did not match Whisper's (`two` vs `2`). H2 is a claim about
  Whisper's normalizer, so content WER must use it.
- **Alternatives considered:** Keep the simplified normalizer and only strip
  punctuation; rejected because content WER would still differ from the
  standard Whisper evaluation.
- **Resolved choices:** `erm`/`er` map to `um`/`uh` as dialectal spellings;
  the Dev-only annotation inventory contains 240 `erm` and 117 `er` events.
  Alignment-based matching is primary so a filler at the wrong position is
  not credited; count matching remains available for diagnostics.
- **Consequences:** The scorer is frozen at schema v2. All scores produced
  with v1 are superseded; B0 and draft numbers must be regenerated with v2.
- **Supersedes:** the scorer part of the Phase 1 freeze.

## Entry template

```markdown
## DNNN — Short title

- **Date:** YYYY-MM-DD
- **Status:** proposed | accepted | superseded
- **Decision:** What was chosen.
- **Reason:** Evidence and constraints.
- **Alternatives considered:** Relevant alternatives.
- **Consequences:** Required follow-up and interpretation.
- **Supersedes:** DNNN or none.
```

## D007 — Pseudo-label filters and reduced run set for the 6 January deadline

- **Date:** 2026-12-28
- **Status:** proposed (needs both team members)
- **Decision:**
  - The R1/R2 filter is normalized WER <= 0.10 with the scorer's content
    normalization (canonical filler spelling, then Whisper's normalizer).
  - R3 adds a filler criterion: zero filler insertions, deletions and
    substitutions (`filler_errors <= 0`).
  - All students train for the same number of steps, so pools of different size
    give the same number of training examples. Retained hours are still reported.
  - Runs: B0-pre, B0, R1, R2, R3; B1 if time allows. R4, R5, B3, AMI and beam
    search are dropped and reported as limitations.
  - One teacher, no cross-training: 2000 steps x 16 segments is under half an
    epoch of the 77,310 training segments, so none is seen twice.
- **Reason:** VoxMM writes most fillers as `uhh`/`umm`. Whisper's released
  normalizer deletes only 129 of 14,922 filler tokens in the training manifest
  (0.9%), so on raw VoxMM spelling the standard filter is not blind to fillers.
  Canonical spelling restores the behavior the filter has on `uh`/`um` corpora.
- **Alternatives considered:** The released normalizer on raw spelling; kept as
  `R1_released_normalizer` in the audit, not trained on.
- **Consequences:** After canonicalization, filler-only differences leave
  normalized WER unchanged by construction; that part of H2 is a property, not a
  finding. The empirical part is how many filler-divergent pseudo-labels the
  filter admits. Thresholds are fixed a priori, not tuned on validation, for lack
  of time. State both in the report.

## D008 — Restore R4, R5 and B3 before the official Test

- **Date:** 2026-12-31
- **Status:** proposed (needs both team members)
- **Decision:**
  - R4, R5 and B3 run as planned in the guideline, one seed each (640), with the
    same 4000 steps as every other student.
  - R4 = R3 plus a filler-event weight. A filler word adds `beta - 1` to its token
    loss (CE and KL), spread over its BPE pieces; `beta = 1` is exactly R3. Train
    `beta` 2 and 4.
  - B3 = R2 without the WER filter, on a random subset with the hours of the R2 pool.
  - Selection rule, on validation with seed 640: highest filler F1 among runs whose
    content WER is at most 1.0 point above R2. It picks the R4 `beta` (2 or 4; if
    neither qualifies, the one with lower content WER) and then the 4-layer run
    (R1-R4) whose recipe R5 uses.
  - Official Test covers the earlier models plus the selected R4, R5 and B3. The
    primary comparison stays R2 -> R3.
- **Reason:** D007 dropped these runs for lack of time, but a student takes about
  7.5 minutes to train on an A100. H4, H5 and the no-filter baseline can be tested.
- **Alternatives considered:** Keep them as limitations (D007).
- **Consequences:** R1-R3 validation results were known when the rule was written;
  R4 results were not. One seed per new run, so small differences are not
  conclusive. AMI and beam search stay dropped unless the team decides otherwise.
- **Supersedes:** the run set of D007; its filters stay.

## D009 — Alignment in the R3 filter, AMI check and decoding control

- **Date:** 2027-01-01
- **Status:** proposed (M. Tunahan Düzyol agrees; Sina Bagherzadeh Khiavi pending)
- **Decision:**
  - All results use `filler_matching: alignment` (D006); count is reported next to
    it. Earlier outputs are rescored from their saved hypotheses.
  - The R3 filter also uses alignment. R3 (seeds 640-642) and R4 (`beta` 2 and 4)
    are trained again on the new pool. R1, R2, B1 and B3 do not use filler errors,
    so they stay.
  - R3 with the alignment filter is the R3 of the primary comparison R2 -> R3,
    whatever its result. The count-filter R3 is reported next to it.
  - The D008 selection rule is unchanged and uses alignment scores.
  - AMI IHM test, greedy, seed 640: zero-shot, B0, R1, R2, R3 and the selected R4
    and R5. Same duration limits as VoxMM, meeting-level bootstrap.
  - Decoding control on VoxMM validation, seed 640: B0, R2 and R3 with beam 5, and
    with the greedy prompt "Um, I was, uh, thinking, hmm, that it is, um, fine."
  - AMI and the decoding control are reported only if they finish before the
    deadline; otherwise they are listed as limitations.
- **Reason:** One matching rule for the filter and the metrics. The count filter
  kept 61,998 segments; 24 of them fail under alignment.
- **Alternatives considered:** Keep the count filter for R3 and disclose it.
- **Consequences:** The pools differ by 0.04%, so a difference between the two R3
  versions is mostly training noise. The official Test had already run for 14
  models, including the count-filter R3, on 2026-12-31. This decision follows from
  D006 and uses no Test score; the report must state the order of events. Test then
  covers 20 models: those 14, three new R3, B3 and the selected R4 and R5.
- **Supersedes:** the run set of D007 and D008 where they drop AMI and beam search.
