# VoxMM labeling scheme

This file is the canonical interpretation of VoxMM transcript markup for the
filler-preservation study. It does not freeze the evaluation scorer by itself;
the scorer and lexicon still require dedicated implementation and tests.

## Markup in the metadata transcripts

| Markup | Meaning | Example |
| --- | --- | --- |
| `{...}` | Interjection / hesitation-style token retained as spoken text | `{uhh}`, `{umm}`, `{hmm}` |
| `<...>` | Disfluent material such as cutoffs or repairs | `<prov>` |
| `(written/spoken)` | Parallel written and spoken numeric forms | `(2/two)`, `(1st/first)` |
| `!...!` | Abbreviation expansion markup | `!o!` |
| `(inaudible)` | Unintelligible span | `(inaudible)` |

For this study:

- Strip annotation delimiters when building lexical references.
- Keep spoken words (`uhh`, `umm`, and so on).
- Do **not** add custom Whisper special tokens for `{interjection}` or
  `<disfluency>`.

## Full interjection list vs frozen filler lexicon

`data/raw/large-dataset/vmm_interjection_list.txt` contains the full VoxMM
interjection vocabulary (50 entries), including conversational tokens such as
`yeah`, `oh`, and `wow`.

The project’s **frozen filler lexicon** for primary filler metrics is narrower.
It targets hesitation fillers and approved spelling variants of:

- `uh` / `uhh`
- `um` / `umm`
- `hmm`
- `mhm`

plus explicitly listed related spellings once the scorer is frozen
(for example `mm`, `mmm`, `erm`, `er` only if accepted into the frozen policy).

Not every VoxMM interjection is a primary filler metric target. Tokens such as
`wow` or `boom` remain useful for data exploration and annotation audits, but
they must not silently redefine the frozen filler evaluation set.

## Content vs verbatim references

Both references are built from the **same** segments:

1. **`verbatim_ref`** — spoken lexical material retained; delimiters stripped;
   fillers kept.
2. **`content_ref`** — Whisper-normalized lexical content used for content WER;
   fillers removed by the frozen policy.

Whisper English normalization may be used only for the normalized content-WER
number. It must never define filler precision, recall, F1, or insertion rates.

## Official Test lock

Official Test video IDs may be counted for inventory. Their transcripts and
evaluation outputs remain locked until validation freezes thresholds and beta.
See [VOXMM_INVENTORY.md](VOXMM_INVENTORY.md).
