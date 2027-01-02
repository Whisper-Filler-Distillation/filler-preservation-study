# Human rating rubric

Two raters score transcripts of the same 24 clips from the official VoxMM Test without
knowing which model wrote them. The models are B1, R2 (B2) and R3 with the alignment
filter, all seed 640. The page is made by `notebooks/06_human_rating.ipynb`. Its text is
in Turkish; this file is the English version.

Listen to the clip as often as needed, then score each transcript from 1 to 5.

| Scale (label on the page) | 1 | 3 | 5 |
|---|---|---|---|
| Faithfulness (Sadakat) | Most of the speech is wrong, missing or invented | A few words or fillers (uh, um) are wrong, missing or extra | Everything spoken is there, fillers included, with nothing extra |
| Readability (Okunurluk) | Cannot be followed | Understandable but tiring | Reads easily |
| Meaning (Anlam) | The speaker's meaning is lost or changed | The main idea is there, one detail is wrong | The meaning is fully kept |

## Rules

- The three scores are independent. A complete transcript that is hard to read can get 5
  for faithfulness and 2 for readability.
- Do not open `anahtar.json` (the model key) and do not discuss scores until both raters
  have finished.
- Scores are not changed afterwards. The result is reported whatever it is.
- The page contains VoxMM audio. Do not publish it or add it to this repository.

## Clips

Chosen at random (seed 640) without looking at model outputs: 3-20 seconds, at least 8
words, at most one clip per video, domains in turn, 16 clips with a filler in the
reference and 8 without. Identical transcripts are shown once and share one score.

## Reported

Cohen's kappa, unweighted and quadratic, for each scale; the mean score of each model and
the paired differences, with bootstrap intervals over clips.
