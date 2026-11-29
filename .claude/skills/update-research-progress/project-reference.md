# Whisper filler-distillation progress controls

The implementation order is:

1. environment and data access
2. video splits, references, frozen scorer
3. filler tokenization and student initialization
4. teacher LoRA and 50% filler-recall gate
5. pseudo-label cache and H2 filter audit
6. R1 then R2 on identical retained IDs
7. R3 then R4 with hour matching when needed
8. B1, B3, and R5
9. AMI, human ratings, decoding controls
10. clustered tables, demo, report, presentation

Do not report training progress while prerequisite scorer/filter evidence is
missing. Course deliverables are a reproducible codebase, live demo, 15–20
page report, and 15-minute presentation plus Q&A.
