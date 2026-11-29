# AIE640 Final Project Guideline (Agent Brief)

**Course:** AIE640 — Artificial Intelligence Applications  
**Institution:** Hacettepe University, Institute of Informatics  
**Instructor:** Assoc. Prof. Dr. Hakan Emekci  
**Team:** Mehmet Tunahan Düzyol (N26120249), Sina Bagherzadeh Khiavi (N26120261)  
**Document role:** Single source of truth for agents building the codebase, running experiments, writing the report, and preparing the demo. Prefer this file over older drafts when they disagree.

**Canonical sources (read in this order if you need more detail):**

1. This guideline.
2. Submitted proposal: `/Users/macbyte/Downloads/AIE640 Project Proposal (IEEE)-2.pdf` (same content as `AIE640 Project Proposal (IEEE).pdf` in the repo root and `docs/project-review/submission/AIE640_Project_Proposal.pdf`).
3. Long method spec: `docs/project-review/whisper-disfluency-proposal.md`.
4. Literature / claim audit: `docs/project-review/whisper-disfluency-audit.md`.
5. Course syllabus: `README.md` (final-project rules, grading, presentation).

Do not treat the earlier RAG ideation HTML as the project topic. It only records instructor-style *proposal rules* (originality, eight papers, baselines, ablations).

---

## 0. How to use this document

You are implementing a **controlled ASR distillation study**, not a generic chatbot or RAG app.

- Execute the frozen plan below. Do not invent a new research question.
- Do not expand the experiment matrix (no extra teachers, no full factorial, no vocabulary extension).
- If something is infeasible, use the listed fallback, document it, and continue.
- A negative result is valid if H2 is measured and results have cluster-bootstrap intervals and per-type tables.
- Keep claims hedged: use **“to our knowledge”**. Never write “no prior work exists” or “first filler evaluation of distilled Whisper”.

---

## 1. Course requirements (must all be satisfied)

From `README.md`. Assessment: **Final Project 60%**, Homework 20%, **Project Presentation 20%**.

### 1.1 What the course demands

Teams of 2–3 build a substantial application that:

- Implements **at least 3 major course concepts** (this project uses four; they must appear in code, not only in prose).
- Is a **novel application or significant extension** of existing techniques (the five-run ablation + dual filter + filler-event weight is that extension; vanilla Distil-Whisper + LoRA is not enough).
- Has **proper evaluation** on held-out data.
- Is **documented and reproducible**.
- Includes a **live technical demo**.

### 1.2 Deliverables

| Deliverable | When (syllabus) | What to produce |
| --- | --- | --- |
| Project proposal | Week 7 | Done: 2-page IEEE/ACL-style PDF with names and student numbers. |
| Mid-term check-in | Week 12 | Status: data access, teacher gate, which runs finished, blockers. |
| Final presentation | Weeks 13–14 | 15 min + 5 min Q&A. Problem, method, results, **live demo**, challenges, future work. |
| Final report | Week 14 | **15–20 pages**. |
| Codebase | With report | Complete, documented, reproducible. |

### 1.3 Presentation format

- 15 minutes + 5 minutes Q&A.
- Content: problem, methodology, results, demo, challenges, future work.
- Demo must be a **working system**, not slides of transcripts only.

### 1.4 Grading weights agents should optimize for

**Final project (60% of course):**

- Technical innovation 40%
- Implementation quality 30%
- Evaluation & analysis 20%
- Documentation 10%

**Presentation (20% of course):**

- Technical content 40%
- Clarity 30%
- Demo quality 20%
- Q&A 10%

### 1.5 Instructor-style scientific rules (from ideation + audit)

The study must contribute a new/modified method, empirical finding, benchmark, or carefully argued negative result. It must:

- Name **closest prior work** (Ginjala 2026, Kordt 2026; acknowledge Lin 2025).
- Cite **≥8 sources, ≥5 peer-reviewed** (already met).
- Include **strong baselines and ablations** (B0–B3, R1–R5).
- Evaluate on **held-out** official VoxMM Test (once).
- Validate **judgment of generated outputs** (human ratings; optional LLM judge only after agreement with humans).
- Ship **reproducible code**.

### 1.6 Course-concept mapping (implement these)

| Chapter | Concept | Where it must appear in the repo |
| --- | --- | --- |
| Ch. 2 | Tokenization | Filler BPE inventory; evaluation normalizer that deletes fillers; whole-word → BPE weight broadcast. |
| Ch. 3 | Encoder–decoder / attention | Frozen teacher encoder; copy maximally spaced decoder layers into the student (4-layer official depth; 2-layer first+last). |
| Ch. 7 | Decoding | Greedy vs beam as a **control**; optional filler-containing initial prompt as a control, not the main method. |
| Ch. 12 | LoRA | Teacher adaptation on VoxMM-train; merge adapters before student extraction and distillation. |
| Optional | LLM-as-judge or n-best rescoring | Only if needed for course-fit / instructor. Always secondary and human-validated. |

**Course-fit risk:** the syllabus asks for an “LLM-based application.” Whisper is a speech encoder–decoder. If the instructor required a text LLM core, add **bounded n-best LLM rescoring** without changing the ASR question. Do not replace the project with RAG.

---

## 2. Frozen research identity

### 2.1 Title

What Does Distillation Lose? Compression-Induced Filler Fidelity in Distilled Whisper Students

### 2.2 One-paragraph problem

Natural speech contains fillers (`uh`, `um`, `hmm`). Clinical, teaching, and speech-research use cases need them transcribed. Standard ASR scoring (Whisper English normalization) **deletes** `uh`, `um`, `hmm`, `mm`, `mhm`, `mmm` before WER. Distil-Whisper trains a smaller student on teacher pseudo-labels and **filters** examples by that normalized WER. A teacher that drops every filler can still look perfect to the filter. A compressed student can therefore omit fillers while keeping a low official WER.

### 2.3 Research question

When a filler-preserving Whisper teacher is distilled into matched **4-** and **2-decoder-layer** students with the Distil-Whisper recipe:

1. How much **lexical filler fidelity** is lost at **matched normalized WER**?
2. Is the **normalized-WER filter** responsible via **sample-selection bias**?
3. Do **filler-preserving selection** and **filler-event-weighted distillation** recover that fidelity?

### 2.4 Defensible contribution (use this wording)

A controlled teacher–student study that (i) measures how much lexical filler output Distil-Whisper-style distillation loses, (ii) tests whether the standard normalized-WER filter is insensitive to filler disagreements, and (iii) evaluates two pipeline mitigations (filler-aware sample selection and filler-event-weighted distillation) at matched content WER.

That combination, to our knowledge, has not been reported. Lin et al. (2025) already evaluate fillers on a distilled/pruned Whisper Turbo via LoRA; we do **not** claim the first filler evaluation of a distilled Whisper.

### 2.5 Hypotheses

| ID | Hypothesis |
| --- | --- |
| **H1** | A 4-layer Distil-Whisper student has **lower filler recall** than its teacher at similar normalized content WER. |
| **H2** | After Whisper English normalization, the WER filter assigns **near-identical scores** to pairs that differ only by filler deletion/insertion, so filler-divergent samples enter the pool at similar rates to filler-matched samples. |
| **H3** | A dual filter (content WER **and** filler-aware / verbatim criterion) **increases student filler recall** at matched content WER after controlling for retained hours. |
| **H4** | Whole-word filler-event weight \(\beta > 1\) further increases recall **and** filler insertions; **report both**. |
| **H5** | A 2-layer student (capacity stress test, not an equal competitor) loses **more** filler fidelity than the 4-layer student under the same recipe. |

Report the H2 filter audit and per-type intervals **regardless of outcome**.

### 2.6 Claims that are forbidden

Do **not** claim:

- First filler evaluation of a distilled Whisper (Lin 2025).
- First observation that Whisper normalization deletes fillers (Whisper Appendix C / `EnglishTextNormalizer`).
- First token-weighted ASR or KD method (Keren 2024; Wang 2021).
- First compressed verbatim Whisper (Turbo, CrisperWhisper, INT8/ONNX).
- That Kordt **proves** distillation deletes filler heads (they masked cross-attention heads after marker training).
- That Hugging Face AMI transcripts are filler-free (displayed text keeps `UM`/`UH`/`HMM`; Kaldi GLM strips them at scoring).
- That official Distil-Whisper checkpoints are fair AMI baselines (they already saw AMI).

---

## 3. Data

### 3.1 Primary: VoxMM v1.0.0

- Paper: Kwak et al., ICASSP 2024. Project: https://mm.kaist.ac.kr/projects/voxmm/
- English in-the-wild conversations, 12 domains, ~289 videos, ~76 hours of utterances.
- License: CC BY 4.0 **metadata**; source video copyright stays with owners. Access by institutional-email form.
- Official splits: **Dev 247 videos**, **Test 42 videos**. **No train split.**
- Video is not distributed. Preprocessor expects `wav/<video>.wav`. Confirm immediately whether the archive has WAVs or only YouTube URLs. **Report usable-video rate.**
- Markup: `{...}` interjection, `<...>` disfluency (cutoffs/repeats), `!...!` abbreviation, `(written/spoken)` numeric pair, `(inaudible)`, `*` rejected.

**Split rule (hard):** split Dev **by video**, stratified by domain and filler rate, into train/validation (example 90/10). **Never split by utterance.** Use official Test **once**, after all thresholds and \(\beta\) are frozen on validation.

**Do not use:** LRS-VoxMM (disfluent utterances removed).

### 3.2 Preprocessing (hard)

Start from official `A-ASR.yaml`, then set:

- `no_diffluency: False` — do not delete disfluent **segments**.
- `default_diffluency_process: word` — keep disfluency text (official `drop` strips `<...>` even if segments are kept).
- `default_interjection_process: word` — `{uh}`, `{um}` become lexical tokens.

Keep official overlap / singing / inaudible / uncertain filters unless an audit shows they remove the only filler-rich speech. Log **segment counts before and after every filter**.

**No vocabulary extension.** Do not add `{interjection}` / `<disfluency>` as Whisper special tokens. Strip delimiters; keep spoken words (`uh`, `um`).

Build two parallel references from the **same** segments:

| Name | Definition |
| --- | --- |
| `content_ref` | Whisper-normalized lexical content; fillers removed by a **frozen** policy. |
| `verbatim_ref` | Spoken lexical material retained; annotation delimiters stripped; no custom Whisper tags. |

### 3.3 Secondary: AMI

- Hugging Face: `edinburghcstr/ami` (`ihm` cleaner lexical check and/or `sdm` more distant acoustics).
- Displayed text retains `UM` / `UH` / `HMM`.
- Score fillers with **our scorer**, never Kaldi `english.glm` or Whisper normalization when measuring fillers.
- Do **not** treat AMI as VoxMM typed `<disfluency>` / `{interjection}` ontology.
- Distill students from **OpenAI Whisper**, not released Distil-Whisper weights.

If VoxMM audio is unusable, AMI becomes the emergency **primary** corpus for **lexical fillers only**. Document the switch.

---

## 4. Models and distillation recipe

### 4.1 Teacher

- `openai/whisper-small.en`
- LoRA on VoxMM-train, adapters **merged** before distillation.
- Independent of any AIE623 checkpoint.

**Week-2 gate:** validation filler recall **≥ 50%**. If it fails, switch teacher to **CrisperWhisper** (Interspeech 2024) and restate the study as distillation from a verbatim teacher. Check the **non-commercial license** before using CrisperWhisper 2.0 Small as a *training* teacher. 2.0 Small may be evaluation-only if the license forbids training use.

### 4.2 Students

- **Primary:** frozen teacher encoder + **4** maximally spaced decoder layers (official `distil-small.en` depth).
- **Stress test:** same encoder + **2** decoder layers (first and last teacher layers). Official notes: 4 layers were the minimum for reasonable small-model accuracy. Treat 2-layer as capacity stress, not an equal competitor.

### 4.3 Distil-Whisper recipe to pin

Implement the **paper** equation and pin a `huggingface/distil-whisper` commit. Current official scripts may use different default weights; do not hide that.

\[
L = 1.0\,L_{\mathrm{PL}} + 0.8\,L_{\mathrm{KL}}
\]

- Copy full teacher encoder, freeze it.
- Shrink decoder only; init student decoder layers from maximally spaced teacher layers.
- \(L_{\mathrm{PL}}\): cross-entropy on teacher **pseudo-labels**.
- \(L_{\mathrm{KL}}\): token-level KL, temperature **2**, with \(T^2\) scaling.
- Standard filter: discard if \(\mathrm{WER}(\mathrm{norm}(y), \mathrm{norm}(\hat y)) > \lambda\). Paper preferred \(\lambda = 10\%\). Tune \(\lambda\) only on validation.

**Feasible claim:** relative filler-fidelity effects under **low-resource** distillation of `whisper-small.en`. Do not claim to reproduce Distil-Whisper’s 21k-hour TPU result.

**Compute envelope:** ~100–200 T4 GPU-hours for five student runs + teacher LoRA after debugging. Run a **200-step** throughput/memory pilot before locking hyperparameters. Prefer **cached teacher logits** if full-vocab KL does not fit. Medium teacher and online KL over ~52k vocab are the main OOM risks.

### 4.4 Dual filter (R3)

Keep the content-WER threshold **and** a filler-aware criterion (unnormalized / verbatim WER, or filler-event error rate), tuned only on validation.

For every filter, log: retained hours, sample count, domain mix, filler prevalence. If populations differ sharply, **hour-match** before attributing gains (Waheed et al., uDistil-Whisper, NAACL 2025).

### 4.5 Filler-event weight (R4)

Multiply loss of tokens that belong to a whole-word filler event by \(\beta \in \{1, 2, 4\}\).

- Define the event on **aligned words**.
- **Broadcast a normalized weight across BPE pieces** so multi-token words are not over-weighted.
- This is a **probe**, not the headline contribution. Cite Keren et al. (2024) as token-weight precursor; Wang et al. (2021) as sample-selection KD only.

---

## 5. Experiment matrix (do not expand)

Sequential runs. Each run changes **one** component of the previous. No full grid.

### 5.1 Runs

| ID | Isolates | Setup |
| --- | --- | --- |
| **R1** | Filter + CE | 4-layer, pseudo-label CE, normalized-WER filter. |
| **R2** | KL term | R1 + 0.8 KL on the **identical retained examples**. |
| **R3** | Dual filter | CE+KL, dual filter (normalized content WER + filler-aware / verbatim). |
| **R4** | Filler weight | R3 + whole-word filler-event weight \(\beta\). |
| **R5** | Depth | 2-layer student, recipe of the **validation-best** 4-layer run. |

Prefer one or two seeds plus cluster bootstrap over an unaffordable three-seed factorial.

### 5.2 Baselines

| ID | What |
| --- | --- |
| **B0** | Teacher after LoRA merge. |
| **B1** | Same-size 4-layer student trained **only** on human `verbatim_ref` (no teacher, no pseudo-label filter). Answers “why not just fine-tune the small model?” |
| **B2** | Distil-Whisper recipe = **R2**. |
| **B3** | R2 without the WER filter, hour-matched to R2 if possible. |
| **External** | CrisperWhisper; CrisperWhisper 2.0 Small only if license allows evaluation. Label 2.0 numbers as non-peer-reviewed vendor/repo evidence. |

---

## 6. Evaluation (frozen scorer)

Implement **one frozen in-house scorer**. Whisper’s English normalizer is used **only** for the normalized content-WER number — never for filler metrics, never as the only reported number.

### 6.1 Primary metrics

- Normalized content WER
- Verbatim lexical WER
- Filler precision / recall / F1 on a **frozen lexicon**: `uh`, `um`, `hmm`, `mhm` and listed spelling variants
- Filler insertion, deletion, substitution rates
- Teacher–student **paired deltas** on the same utterances
- Parameters, serialized size, peak VRAM, real-time factor

### 6.2 Secondary / exploratory

- VoxMM `{interjection}` vs `<disfluency>` span F1 only if alignment is reliable
- Per-type breakdown (`uh` vs `um` vs `mhm`; cutoffs if scored)
- 12-domain breakdown
- Speaker filler-rate quartiles
- AMI lexical-filler check and/or normalized OOD WER

### 6.3 Statistics

- VoxMM: **video-level** paired cluster bootstrap, 95% intervals.
- AMI: **meeting-level** cluster bootstrap.
- Do not treat segments from one video as independent.

### 6.4 Human judgment

- Two teammates, **blind** to model identity.
- 20–30 stratified clips (not 150 unless time remains) from **B1, B2, and the proposed model**.
- Separate 1–5 ratings: (i) faithfulness to what was spoken **including fillers**, (ii) readability, (iii) preservation of intended meaning.
- Report Cohen’s \(\kappa\).
- **Do not collapse faithfulness and readability.**
- Optional LLM judge: secondary only, validated against these ratings.

### 6.5 Decoding control (course Ch. 7)

Report greedy vs beam, and whether a filler-containing initial prompt changes filler emission. This is a **control**, not the main method.

---

## 7. Demo (required)

Live path:

1. Audio file or microphone in.
2. Teacher vs student transcripts side by side.
3. Show: normalized WER, verbatim WER, filler F1, latency, model size.

Precompute fingerprints for the demo set; run **one short clip live**. Demo quality is 20% of the presentation grade.

---

## 8. Recommended repository layout

Build the **project code in this AIE640 repo** (or a clearly named subfolder). Do not mix experiment code into `Lab-Notebooks/`. Suggested layout:

```text
projects/whisper-filler-distill/
  README.md                 # how to install, data, run, eval, demo
  pyproject.toml / requirements.lock
  configs/
    data.yaml               # splits, preprocessing flags
    teacher_lora.yaml
    distill.yaml            # λ, β, layer maps, loss weights
    scorer.yaml             # frozen lexicon and normalizer policy
  src/
    data/                   # VoxMM/AMI ingest, video splits, refs
    tokenize/               # filler BPE inventory, weight broadcast
    models/                 # student init from spaced decoder layers
    distill/                # PL CE, KL, filters, β weighting
    eval/                   # frozen scorer, bootstrap, breakdowns
    demo/                   # Gradio/Streamlit or simple CLI
  scripts/
    00_download_check.py    # usable-video rate
    01_prepare_splits.py
    02_train_teacher_lora.py
    03_cache_pseudolabels.py
    04_filter_audit_h2.py
    05_train_student.py     # --run R1|R2|R3|R4|R5|B1|B3
    06_eval.py
    07_human_sample.py
    08_demo.py
  artifacts/                # gitignored weights, caches, retained-id lists
  docs/
    rating_rubric.md
    reproducibility.md
```

Pin: Python env lockfile, `distil-whisper` commit hash, Hugging Face model revisions, LoRA config, seeds, filter thresholds, \(\beta\).

### Reproducibility publish list

- VoxMM request documentation
- Video-level split manifests
- Exact preprocessing YAML
- Usable-URL / missing-audio list
- Teacher/student revisions and LoRA config
- Pinned `distil-whisper` commit
- Filter thresholds, \(\beta\), seeds
- Environment lockfile
- Evaluation scripts (frozen scorer)
- Retained-example lists for R1–R4
- Human rubric and raw scores

---

## 9. Implementation order (agents: follow this)

Do not start R4 training before the scorer and H2 audit exist.

1. **Environment.** GPU (T4 or better), lockfile, pin commits.
2. **Data access.** VoxMM form / archive; WAV vs YouTube; usable-video rate; AMI load as backup.
3. **Splits + scorer.** Freeze video splits. Freeze lexicon and both reference views. Unit-test that Whisper normalization deletes the filler list.
4. **Tokenization audit.** How `uh`/`um`/`hmm` tokenize; weight-broadcast helper.
5. **Student init.** Copy frozen encoder; map 4 and 2 decoder layers from maximally spaced teacher layers.
6. **Teacher LoRA.** Train, merge, run 50% filler-recall gate. Fallback to CrisperWhisper if needed.
7. **Pseudo-label cache.** Teacher transcripts (and logits if KL fits).
8. **H2 filter audit.** Show normalized WER is blind to filler-only edits on the actual training pool.
9. **R1 then R2.** R2 must use **the same retained example IDs** as R1.
10. **R3 then R4.** Hour-match if retention differs. Tune \(\lambda\), dual criterion, \(\beta\) **only on validation**.
11. **B1 and B3.** B1 = human verbatim fine-tune of 4-layer student. B3 = no WER filter.
12. **R5.** 2-layer, validation-best 4-layer recipe.
13. **AMI check.** Custom scorer only.
14. **Human ratings + \(\kappa\).** Optional LLM judge after that.
15. **Decoding control.** Greedy vs beam (± filler prompt).
16. **Bootstrap tables, demo, report, slides.**

Official Test is **one shot**. No test-driven hyperparameter search.

---

## 10. Six-week execution calendar (proposal)

Map onto remaining course weeks (check-in Week 12, presentations Weeks 13–14, report Week 14).

| Week | Work |
| --- | --- |
| **W1** | VoxMM access, WAV check, disable `no_diffluency` + keep words, filler inventory, AMI load, freeze splits and scorer. |
| **W2** | Teacher LoRA, 50% recall gate, 200-step memory/throughput pilot, cache pseudo-labels. |
| **W3** | R1–R2 and H2 filter audit. |
| **W4** | R3–R4; hour-matched comparison if needed. |
| **W5** | R5, AMI, human ratings and \(\kappa\). |
| **W6** | Cluster bootstrap, error tables, demo, 15–20 page report, presentation. |

A 10–12 week calendar only adds a second seed, a fuller AMI raw-annotation audit, and more human clips — not more experimental factors.

---

## 11. Risks and required responses

| Risk | Response |
| --- | --- |
| Instructor requires an LLM core | Bounded n-best rescoring; keep the ASR question. |
| VoxMM audio missing / dead YouTube URLs | Report usable-video rate in W1; AMI lexical-filler fallback. |
| Teacher omits fillers | Recall ≥ 50% gate; CrisperWhisper teacher. |
| Filter changes training population | Report mix; hour-match retained sets. |
| \(\beta\) invents fillers | Report insertion rate separately. |
| Small effect size | Video-cluster bootstrap; per-type tables. |
| Whisper may have seen VoxMM YouTube sources | Disclose possible contamination; cannot rule it out. |
| Nearby 2026 papers | Scholar alert; “to our knowledge”. |
| Colab / T4 limits | Small teacher, cached pseudo-labels, five runs only. |
| AIE623 topical overlap | Independent teacher; no reused checkpoint. |
| CrisperWhisper 2.0 license | Evaluation-only unless license allows training. |

---

## 12. Final report skeleton (15–20 pages)

Write to the submitted proposal. Suggested structure:

1. Introduction and research questions  
2. Related work (Ginjala, Kordt, Lin, Distil-Whisper, CrisperWhisper, filler ASR)  
3. Course-concept background (tokenization, encoder–decoder student init, decoding, LoRA) — short  
4. Data and preprocessing (usable-video rate, YAML flags, split manifests)  
5. Method (teacher gate, loss, filters, \(\beta\), sequential runs, baselines)  
6. Evaluation protocol (scorer, metrics, bootstrap, human rubric)  
7. Results (H1–H5, tables with 95% CIs, insertions vs deletions, domains)  
8. Analysis (selection-bias audit H2, error examples, decoding control)  
9. Efficiency (size, VRAM, RTF)  
10. Demo description  
11. Limitations (contamination, compute, licenses)  
12. Conclusion and future work  
13. Reproducibility appendix (commits, configs, retained-id hashes)

---

## 13. Presentation checklist

- [ ] Problem in one slide: normalization hides fillers; distillation may copy that blindness.
- [ ] Question + hypotheses H1–H5.
- [ ] Closest prior work vs our claim (Ginjala / Kordt / Lin).
- [ ] Method diagram: teacher LoRA → filter → student 4/2 layers.
- [ ] Results: content WER vs filler F1; teacher–student deltas; H2 audit.
- [ ] Live demo: audio in, two transcripts, both WERs, filler F1, latency, size.
- [ ] Limitations and negative-result interpretation if needed.
- [ ] Q&A notes: why not vocab tags; why not public Distil-Whisper on AMI; why hour-matching.

---

## 14. Bibliography (use these; do not drop closest work)

Peer-reviewed unless noted.

1. Radford et al., ICML 2023 — Whisper; Appendix C filler deletion at eval.  
2. Gandhi, von Platen, Rush, arXiv:2311.00430 — Distil-Whisper recipe (**not** counted as PR).  
3. Ginjala et al., IMPACT-SPEECH @ EMNLP 2026 — closest prior 1 (fairness under compression).  
4. Kordt et al., Interspeech 2026 — closest prior 2 (filler heads in decoder cross-attention).  
5. Lin et al., SLaTE 2025 — strongest novelty threat (LoRA on Turbo with um/uh labels).  
6. Kwak et al., ICASSP 2024 — VoxMM.  
7. Kim & Rush, EMNLP 2016 — sequence-level KD.  
8. Wang et al., ACL 2021 — selective KD (samples, NMT).  
9. Keren, Zhou, Kalinli, IEEE SLT 2024 — token-weighted ASR precursor.  
10. Hu et al., ICLR 2022 — LoRA.  
11. Waheed, Kadaoui, Abdul-Mageed, ACL 2024 — Distil-Whisper transferred to Arabic.  
12. Wagner, Thallinger, Zusag (CrisperWhisper), Interspeech 2024.  
13. Husain, Pandey, Singh, Interspeech 2026 — filler recall on accented conversational ASR.  
14. Akinrintoyo et al., Interspeech 2025 — WhisperD.  
15. Amann et al., IEEE SLT 2024 — Whisper disfluency transcription.  
16. Romana, Koishida, Mower Provost, TASLP 2024.  
17. Waheed et al., NAACL 2025 — uDistil-Whisper (hour-matched filter comparisons).  

Background only unless you have read them: Mihajlik et al. 2024; Horii et al. 2022; Muthu et al. ICDSBS 2026 (do not cite unread “52 studies”); Wu 2023 Cambridge MPhil; LRS-VoxMM arXiv (do not use the dataset).

---

## 15. Agent working rules (short)

1. Implement the frozen plan; do not redesign the science.  
2. Never peek at official Test until thresholds and \(\beta\) are frozen.  
3. Never split VoxMM by utterance.  
4. Never add custom Whisper tags.  
5. Never score fillers with Whisper normalization or AMI Kaldi GLM.  
6. Never initialize students from public Distil-Whisper if AMI is used.  
7. R2 must reuse R1’s retained example IDs.  
8. Log retained hours / filler rate for every filter; hour-match if they diverge.  
9. Report insertions separately whenever \(\beta > 1\).  
10. Hedge novelty; cite Lin; name Ginjala and Kordt.  
11. Course concepts must be visible in code paths listed in §1.6.  
12. Ship scorer, splits, demo, and report-quality tables — not only training scripts.

---

## 16. First commands for a coding agent

1. Create `projects/whisper-filler-distill/` with the layout in §8.  
2. Add a lockfile and a README that documents VoxMM access, AMI, GPU, and pinned commits (leave hashes as `TODO` until chosen).  
3. Implement the frozen filler lexicon and a scorer that emits content WER, verbatim WER, and filler P/R/F1.  
4. Write a unit test: Whisper English normalizer deletes `uh/um/hmm/mm/mhm/mmm`, and the filler scorer does **not**.  
5. Implement video-level stratified split code that refuses utterance-level splits.  
6. Stop and report if VoxMM WAVs are missing; do not fake audio.

That is enough to start the codebase without waiting on GPU training.
