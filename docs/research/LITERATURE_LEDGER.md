# Literature and claim ledger

This ledger prevents novelty drift and unsupported report language. “Verified”
means the claim is supported by the project guideline/proposal audit; the team
must still retain the paper and page/section evidence used in the final report.

## Closest and required work

| ID | Work | Status | Relevance and safe use |
|---|---|---|---|
| L01 | Radford et al., ICML 2023, Whisper | Required / verified | Whisper architecture and Appendix C normalization behavior. Do not claim filler deletion by the normalizer is new. |
| L02 | Gandhi et al., arXiv:2311.00430, Distil-Whisper | Required / verified | Teacher–student recipe, pseudo-label filter, decoder compression. It is not peer reviewed. Pin the implemented repository commit and distinguish paper weights from current script defaults. |
| L03 | Ginjala et al., IMPACT-SPEECH @ EMNLP 2026 | Closest prior work | Compression/fairness audit of Whisper. Name explicitly when positioning contribution. |
| L04 | Kordt et al., Interspeech 2026 | Closest prior work | Filler marker emission and decoder cross-attention heads. Do not say it proves distillation deletes filler heads. |
| L05 | Lin et al., SLaTE 2025 | Strongest novelty threat | Evaluates fillers on a distilled/pruned Whisper Turbo variant with LoRA. Therefore, never claim the first filler evaluation of a distilled Whisper. |
| L06 | Kwak et al., ICASSP 2024, VoxMM | Required / verified | Primary corpus, annotation and official split facts. Record usable source-media rate. |
| L07 | Kim & Rush, EMNLP 2016 | Background | Sequence-level knowledge distillation. |
| L08 | Wang et al., ACL 2021 | Precursor | Selective knowledge distillation at sample level; do not claim sample selection itself is new. |
| L09 | Keren et al., IEEE SLT 2024 | Precursor | Token-weighted ASR; filler-event weighting is a probe, not a new loss family. |
| L10 | Hu et al., ICLR 2022, LoRA | Required | Teacher adaptation method. |
| L11 | Waheed et al., ACL 2024 | Required comparison | Distilling Whisper for Arabic; supports distilling from OpenAI Whisper rather than using a released student. |
| L12 | Wagner, Thallinger, Zusag, Interspeech 2024 | Required fallback/reference | CrisperWhisper verbatim transcription; verify license before training use. |
| L13 | Waheed et al., NAACL 2025, uDistil-Whisper | Required method control | Supports retained-hour matching when filters change training populations. |
| L14 | Amann et al., IEEE SLT 2024 | Related work | Whisper disfluency transcription. |
| L15 | Akinrintoyo et al., Interspeech 2025, WhisperD | Related work | Dementia speech and filler detection. |
| L16 | Romana et al., TASLP 2024 | Related work | Disfluency detection from untranscribed speech. |

## Claim matrix

| Proposed report claim | Evidence required | Current state |
|---|---|---|
| Compression lowers filler recall at matched content WER | B0 vs R2 paired validation/test deltas with video-cluster 95% intervals | Not measured |
| Normalized-WER filtering is insensitive to filler-only edits | H2 audit on the actual training pool, matched/divergent retention tables | Not measured |
| Dual filtering recovers filler fidelity | R2 vs R3, matched retained hours when needed | Not measured |
| Filler-event weighting improves recall | R3 vs R4 plus insertion rates and beta chosen on validation | Not measured |
| Two decoder layers lose more fidelity | Best 4-layer run vs R5, framed as capacity stress test | Not measured |
| The combined controlled study is not previously reported | Search and compare L03–L05 plus updated scholar search | “To our knowledge” only |

## Forbidden claims

- “First filler evaluation of a distilled Whisper.”
- “First observation that Whisper normalization deletes fillers.”
- “First token-weighted ASR/KD loss.”
- “First compressed verbatim Whisper.”
- “Kordt proves distillation deletes filler heads.”
- “Hugging Face AMI transcripts are filler-free.”
- “Released Distil-Whisper checkpoints are fair AMI baselines.”
- “No prior work exists.”

## Before report freeze

- [ ] Store full citation metadata for every cited work.
- [ ] Verify at least eight sources and at least five peer-reviewed sources.
- [ ] Record page/section evidence for every non-obvious factual claim.
- [ ] Re-run a literature search for nearby 2026 work.
- [ ] Reconcile every result claim with a completed experiment run ID.
- [ ] Use “to our knowledge” for the contribution statement.
