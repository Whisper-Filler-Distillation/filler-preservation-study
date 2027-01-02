# Results

Aggregate scores only. VoxMM audio, transcripts and model outputs are not redistributed.
All filler scores use `filler_matching: alignment` (D006). Values are percentages and
means over the listed seeds.

Decisions D007-D009, which define these runs, are still marked "proposed" in
[DECISIONS.md](DECISIONS.md); see issue #4.

## Main table

| System | Seeds | Filler recall | Filler precision | Filler F1 | Content WER | Verbatim WER |
|---|---|---|---|---|---|---|
| **Official Test: 42 videos, 6,122 segments** | | | | | | |
| Zero-shot small.en | -- | 9.1 | 93.4 | 16.5 | 9.9 | 11.8 |
| B0: teacher | -- | 89.3 | 74.9 | 81.5 | 10.0 | 10.3 |
| R1: WER filter, CE | 3 | 88.2 | 84.5 | 86.3 | 12.6 | 12.6 |
| R2: R1 + KL | 3 | 88.7 | 85.9 | 87.3 | 10.7 | 10.7 |
| R3: dual filter | 3 | 88.3 | 85.4 | 86.8 | 11.3 | 11.3 |
| R3-count: count filter | 3 | 88.4 | 85.2 | 86.8 | 11.3 | 11.4 |
| R4: R3, beta 2 | 1 | 88.8 | 84.5 | 86.6 | 11.1 | 11.1 |
| R5: R3, 2 layers | 1 | 85.9 | 83.3 | 84.6 | 16.1 | 16.1 |
| B1: human labels | 3 | 87.8 | 71.0 | 78.4 | 13.3 | 13.8 |
| B3: R2, no WER filter | 1 | 88.5 | 73.1 | 80.0 | 14.4 | 14.7 |
| **Validation: 27 videos, 11,125 segments** | | | | | | |
| Zero-shot small.en | -- | 8.0† | 25.6† | 12.2† | 14.3 | 15.4 |
| B0: teacher | -- | 77.0 | 68.8 | 72.7 | 12.0 | 12.1 |
| R1: WER filter, CE | 3 | 75.4 | 65.7 | 70.2 | 16.0 | 16.0 |
| R2: R1 + KL | 3 | 76.9 | 64.5 | 70.1 | 14.0 | 14.1 |
| R3: dual filter | 3 | 76.6 | 68.7 | 72.4 | 14.2 | 14.3 |
| R3-count: count filter | 3 | 76.6 | 68.3 | 72.2 | 14.3 | 14.4 |
| R4: R3, beta 2 | 1 | 77.8 | 66.3 | 71.6 | 14.5 | 14.6 |
| R5: R3, 2 layers | 1 | 74.4 | 64.7 | 69.2 | 18.6 | 18.7 |
| B1: human labels | 3 | 75.7 | 48.9 | 59.2 | 17.5 | 18.0 |
| B3: R2, no WER filter | 1 | 77.0 | 37.9 | 50.8 | 19.2 | 20.1 |

† scored by per-segment counts, not by alignment.

**Primary comparison (R2 -> R3, filler precision and F1).** Validation precision +4.2
points; official Test -0.5 (95% interval -5.3 to 4.3 over seeds, -4.4 to 2.0 over
videos). The validation gain did not replicate. Recall did not rise on either set.

The Test ran in two parts: 14 models on 2026-12-31, then B3, the three
alignment-filter R3 models, R4 and R5 on 2027-01-02. Each model was scored once.

## Size and speed

Tesla T4, 200 validation segments, one at a time, half precision, greedy.

| Model | Parameters | File | Peak GPU memory | Median latency | RTF |
|---|---|---|---|---|---|
| Teacher, 12 decoder layers | 241.7 M | 967 MB | 576 MB | 179 ms | 0.079 |
| Student, 4 layers (R3) | 166.1 M | 665 MB | 383 MB | 90 ms | 0.040 |
| Student, 2 layers (R5) | 147.2 M | 589 MB | 343 MB | 73 ms | 0.032 |

## Speaker filler rate

From `scripts/09_speaker_error_breakdown.py`; intervals are in [results/](results/).
Groups use word-weighted terciles of the training speakers.

| Speakers | Reference fillers | Recall B0 | R2 | R3 | R5 | Precision B0 | R2 | R3 | R5 |
|---|---|---|---|---|---|---|---|---|---|
| **Official Test** | | | | | | | | | |
| low | 1 | -- | -- | -- | -- | 5.0 | 4.7 | 6.0 | 5.3 |
| middle | 206 | 80.1 | 79.4 | 79.4 | 75.2 | 78.6 | 77.6 | 79.7 | 73.5 |
| high | 1,050 | 91.0 | 90.5 | 90.0 | 88.0 | 75.4 | 89.2 | 87.7 | 86.6 |
| **Validation** | | | | | | | | | |
| low | 56 | 48.2 | 51.2 | 49.4 | 48.2 | 28.1 | 27.5 | 31.1 | 27.6 |
| middle | 488 | 73.8 | 72.2 | 72.3 | 70.7 | 62.3 | 55.9 | 60.5 | 56.7 |
| high | 445 | 84.3 | 85.3 | 84.6 | 81.8 | 86.4 | 85.2 | 87.5 | 84.7 |

## Fate of reference fillers

Percent of reference fillers, then wrong output fillers per seed.

| System | Kept | Other filler | Became a word | Deleted | Inserted | Written for a word |
|---|---|---|---|---|---|---|
| **Official Test** | | | | | | |
| B0 | 89.3 | 3.7 | 4.5 | 2.5 | 229 | 101 |
| R2 | 88.7 | 3.6 | 4.6 | 3.0 | 32 | 106 |
| R3 | 88.3 | 3.5 | 4.9 | 3.4 | 52 | 94 |
| R5 | 85.9 | 3.6 | 6.5 | 4.0 | 44 | 128 |
| **Validation** | | | | | | |
| B0 | 77.0 | 3.5 | 12.2 | 7.2 | 75 | 236 |
| R2 | 76.9 | 3.2 | 11.5 | 8.4 | 102 | 286 |
| R3 | 76.6 | 2.8 | 12.3 | 8.4 | 61 | 257 |
| R5 | 74.4 | 2.8 | 13.5 | 9.2 | 72 | 301 |

## Known scorer limit

The scorer joins `mm-hmm` into `mhm` but not the spaced form `mm hmm`. Joining it
afterwards changes no R2 or R3 score on VoxMM. On AMI (seed 640) it lowers the R3
precision gain over R2 from 4.5 to 3.6 points. The frozen scorer was not changed.
