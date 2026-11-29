# Whisper filler-distillation analysis controls

Primary metrics:

- normalized content WER
- verbatim lexical WER
- filler precision, recall, and F1
- filler insertion, deletion, and substitution rates
- teacher–student paired deltas
- parameters, serialized size, peak VRAM, and real-time factor

Required controls:

- R1 vs R2 uses identical retained IDs.
- R2 vs R3 is retained-hour matched when filter populations differ.
- R3 vs R4 reports whether recall gains increase insertions.
- R5 is interpreted as a capacity stress test.
- VoxMM uses video-level paired cluster bootstrap.
- AMI uses meeting-level paired cluster bootstrap.
- Human faithfulness and readability remain separate.
- H2 and per-filler intervals are reported regardless of outcome.
