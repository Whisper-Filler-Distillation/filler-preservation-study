#!/usr/bin/env python3
"""Filler scores by speaker filler rate, and what each filler error turns into.

Speakers are grouped by their own reference filler rate. The two cut points are the
word-weighted terciles of the training speakers, so they use no evaluation data.
Pass one --system per hypotheses.jsonl; files with the same name are seeds and pooled:

    python scripts/09_speaker_error_breakdown.py --manifest .../validation.jsonl \
        --system R2=a/hypotheses.jsonl --system R2=b/hypotheses.jsonl \
        --compare R2:R3 --output breakdown.json

Writes counts and rates only, no transcripts.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from whisper_filler_distill.data.manifest import read_jsonl
from whisper_filler_distill.eval.bootstrap import (
    FIELDS,
    bootstrap_ci,
    cluster_counts,
    metrics_from_counts,
)
from whisper_filler_distill.eval.normalizer import (
    load_scorer_config,
    verbatim_normalize,
)
from whisper_filler_distill.eval.scorer import align, score_transcripts, tokenize

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MANIFESTS = PROJECT_ROOT / "data" / "processed" / "voxmm" / "manifests"
METADATA = PROJECT_ROOT / "data" / "raw" / "large-dataset" / "vmm_metadata.zip"
GROUPS = ("low", "middle", "high")
REPORTED = ("filler_recall", "filler_precision", "filler_f1", "content_wer")


def speakers_of(rows: list[dict], metadata: Path) -> dict[str, tuple[str, str]]:
    """Segment id -> (video id, speaker id); speaker ids are kept per video."""
    wanted = defaultdict(set)
    for r in rows:
        wanted[r["video_id"]].add(r["id"])
    out = {}
    with ZipFile(metadata) as archive:
        for video, ids in wanted.items():
            for seg in json.loads(archive.read(f"metadata/{video}.json"))["segments"]:
                key = f"{video}-{seg['segment_index']}"
                if key in ids:
                    out[key] = (video, seg["speaker_id"])
    if len(out) != len(rows):
        raise ValueError(f"{len(rows) - len(out)} segments have no speaker")
    return out


def speaker_rates(rows, speakers, config) -> dict[tuple[str, str], tuple[int, int]]:
    """Speaker -> (fillers, words) in the verbatim references."""
    out = defaultdict(lambda: [0, 0])
    for r in rows:
        words = tokenize(verbatim_normalize(r["verbatim_ref"], config))
        out[speakers[r["id"]]][0] += sum(w in config.filler_types for w in words)
        out[speakers[r["id"]]][1] += len(words)
    return {k: tuple(v) for k, v in out.items()}


def terciles(rates: dict) -> tuple[float, float]:
    """Filler rates below which one and two thirds of all words are spoken."""
    pairs = sorted((f / n, n) for f, n in rates.values() if n)
    share = np.cumsum([n for _, n in pairs]) / sum(n for _, n in pairs)
    return tuple(pairs[int(np.searchsorted(share, q))][0] for q in (1 / 3, 2 / 3))


def group_of(fillers: int, words: int, cuts: tuple[float, float]) -> str:
    rate = fillers / words if words else 0.0
    return GROUPS[int(rate > cuts[0]) + int(rate > cuts[1])]


def error_types(reference: str, hypothesis: str, config) -> Counter:
    """Fate of every reference filler and origin of every wrong output filler."""
    out = Counter()
    fillers = config.filler_types
    ref, hyp = (
        tokenize(verbatim_normalize(t, config)) for t in (reference, hypothesis)
    )
    for op, a, b in align(ref, hyp):
        if a in fillers:
            if op == "ok":
                out["kept"] += 1
            elif b is None:
                out["deleted"] += 1
            else:
                out["other_filler" if b in fillers else "became_word"] += 1
        elif b in fillers:
            out["inserted" if a is None else "replaced_word"] += 1
    return out


def rates_with_ci(counts: np.ndarray, resamples: int) -> dict:
    """Micro-averaged rates with a video-level bootstrap interval; 0/0 is None."""
    out = {}
    for k in REPORTED:
        value = float(metrics_from_counts(counts.sum(0))[k])
        out[k] = None
        if not np.isnan(value):
            ci = bootstrap_ci(
                lambda w, k=k: metrics_from_counts(w @ counts)[k],
                len(counts),
                resamples=resamples,
                seed=640,
            )
            out[k] = {"value": value, "ci95": [float(x) for x in ci]}
    return out


def difference_with_ci(a: np.ndarray, b: np.ndarray, resamples: int) -> dict:
    """b - a on the same resampled videos."""
    out = {}
    for k in REPORTED:

        def delta(w, k=k):
            return metrics_from_counts(w @ b)[k] - metrics_from_counts(w @ a)[k]

        value = float(delta(np.ones(len(a))))
        out[k] = None
        if not np.isnan(value):
            ci = bootstrap_ci(delta, len(a), resamples=resamples, seed=640)
            out[k] = {"value": value, "ci95": [float(x) for x in ci]}
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=MANIFESTS / "validation.jsonl")
    parser.add_argument(
        "--train-manifest", type=Path, default=MANIFESTS / "train.jsonl"
    )
    parser.add_argument("--metadata", type=Path, default=METADATA)
    parser.add_argument("--system", action="append", required=True, help="NAME=FILE")
    parser.add_argument("--compare", action="append", default=[], help="A:B")
    parser.add_argument("--resamples", type=int, default=10000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    config = load_scorer_config()
    train = read_jsonl(args.train_manifest)
    cuts = terciles(speaker_rates(train, speakers_of(train, args.metadata), config))

    rows = read_jsonl(args.manifest)
    speakers = speakers_of(rows, args.metadata)
    rates = speaker_rates(rows, speakers, config)
    groups = {s: group_of(*rates[s], cuts) for s in rates}
    videos = sorted({r["video_id"] for r in rows})

    files = defaultdict(list)
    for item in args.system:
        name, path = item.split("=", 1)
        files[name].append(Path(path))

    counts, errors = {}, {}
    for name, paths in files.items():
        total = {g: np.zeros((len(videos), len(FIELDS))) for g in GROUPS}
        errors[name] = Counter()
        for path in paths:
            hyps = {r["id"]: r["hypothesis"] for r in read_jsonl(path)}
            if hyps.keys() != speakers.keys():
                raise SystemExit(f"{path} does not cover exactly the manifest segments")
            for g in GROUPS:
                part = [r for r in rows if groups[speakers[r["id"]]] == g]
                total[g] += cluster_counts(
                    [
                        score_transcripts(
                            r["verbatim_ref"], hyps[r["id"]], config=config
                        )
                        for r in part
                    ],
                    [r["video_id"] for r in part],
                    videos,
                )
            for r in rows:
                errors[name] += error_types(r["verbatim_ref"], hyps[r["id"]], config)
        counts[name] = total

    report = {
        "manifest": args.manifest.name,
        "cut_points_from_train": cuts,
        "groups": {
            g: {
                "speakers": sum(v == g for v in groups.values()),
                "reference_fillers": sum(
                    rates[s][0] for s, v in groups.items() if v == g
                ),
                "reference_words": sum(
                    rates[s][1] for s, v in groups.items() if v == g
                ),
            }
            for g in GROUPS
        },
        "systems": {
            n: {
                "files": len(files[n]),
                "by_speaker_rate": {
                    g: rates_with_ci(c[g], args.resamples) for g in GROUPS
                },
                "error_types": dict(errors[n]),
            }
            for n, c in counts.items()
        },
        "differences": {
            pair: {
                g: difference_with_ci(
                    *(counts[n][g] for n in pair.split(":")), args.resamples
                )
                for g in GROUPS
            }
            for pair in args.compare
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
