#!/usr/bin/env python3
"""Filter teacher pseudo-labels and audit the filter for H2.

Writes retained_<run>.txt for R1 and R3 (R2 reuses R1's list) and audit.json:
population of each pool, retention of filler-matched vs filler-divergent
segments, and how much each criterion moves when only fillers are deleted.
R1_released_normalizer is the R1 filter without canonical filler spellings; it is
audited but not trained on.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

from whisper_filler_distill.data.manifest import read_jsonl
from whisper_filler_distill.distill.filters import ids_sha256, keeps, pair_scores
from whisper_filler_distill.eval.bootstrap import bootstrap_ci
from whisper_filler_distill.eval.normalizer import (
    load_scorer_config,
    verbatim_normalize,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED = PROJECT_ROOT / "data" / "processed" / "voxmm"
RUNS = ("R1", "R3")
CRITERIA = ("normalized_wer", "released_wer", "verbatim_wer")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pseudo-labels", type=Path, required=True)
    parser.add_argument(
        "--manifest", type=Path, default=PROCESSED / "manifests" / "train.jsonl"
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resamples", type=int, default=10000)
    args = parser.parse_args()

    labels = {r["id"]: r["pseudo_label"] for r in read_jsonl(args.pseudo_labels)}
    manifest = read_jsonl(args.manifest)
    missing = sum(r["id"] not in labels for r in manifest)
    if missing:
        raise SystemExit(f"{missing} segments have no pseudo-label; finish step 03")

    types = load_scorer_config().filler_types
    rows = []
    for r in manifest:
        ref, hyp = r["verbatim_ref"], labels[r["id"]]
        row = {
            "id": r["id"],
            "video_id": r["video_id"],
            "domain": r["domain"],
            "seconds": r["end"] - r["start"],
            **pair_scores(ref, hyp),
        }
        if row["reference_fillers"]:
            # Counterfactual pseudo-label: a perfect transcript minus its fillers.
            words = verbatim_normalize(ref).split()
            stripped = pair_scores(ref, " ".join(w for w in words if w not in types))
            for key in CRITERIA:
                row[f"drop_fillers_{key}"] = stripped[key]
        rows.append(row)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "scores.jsonl").open(
        "w", encoding="utf-8", newline="\n"
    ) as out:
        out.writelines(json.dumps(r) + "\n" for r in rows)

    with_fillers = [r for r in rows if r["reference_fillers"]]
    audit = {
        "unfiltered": _population(rows),
        "filler_deletion_only": {
            "segments": len(with_fillers),
            **{
                key: _describe([r[f"drop_fillers_{key}"] for r in with_fillers])
                for key in CRITERIA
            },
        },
        "filters": {},
    }
    released = [{**r, "normalized_wer": r["released_wer"]} for r in rows]
    for run, pool in (
        *((run, rows) for run in RUNS),
        ("R1_released_normalizer", released),
    ):
        config = yaml.safe_load(
            (PROJECT_ROOT / "configs" / "experiments" / f"{run[:2]}.yaml").read_text(
                encoding="utf-8"
            )
        )["data"]
        kept = [r for r in pool if keeps(r, config)]
        ids = [r["id"] for r in kept]
        (args.output_dir / f"retained_{run}.txt").write_text(
            "\n".join(ids) + "\n", encoding="utf-8"
        )
        audit["filters"][run] = {
            "config": config,
            "retained_ids_sha256": ids_sha256(ids),
            "population": _population(kept),
            "retention_of_filler_segments": _retention(
                with_fillers, set(ids), args.resamples
            ),
        }
    (args.output_dir / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2))
    return 0


def _population(rows: list[dict]) -> dict:
    words = sum(r["reference_words"] for r in rows)
    domains = Counter(r["domain"] for r in rows)
    ref, hyp, matched = (
        sum(r[k] for r in rows)
        for k in ("reference_fillers", "hypothesis_fillers", "filler_matches")
    )
    return {
        "segments": len(rows),
        "hours": round(sum(r["seconds"] for r in rows) / 3600, 2),
        "domain_share": {
            d: round(n / len(rows), 4) for d, n in sorted(domains.items())
        },
        "reference_fillers": ref,
        "pseudo_label_fillers": hyp,
        "pseudo_label_filler_recall": matched / ref if ref else None,
        "reference_fillers_per_100_words": 100 * ref / words if words else None,
        "pseudo_label_fillers_per_100_reference_words": (
            100 * hyp / words if words else None
        ),
    }


def _describe(values: list[float]) -> dict:
    if not values:
        return {}
    return {
        "mean": float(np.mean(values)),
        "share_exactly_zero": float(np.mean(np.array(values) == 0)),
        "share_above_0.10": float(np.mean(np.array(values) > 0.10)),
    }


def _retention(rows: list[dict], kept: set[str], resamples: int) -> dict:
    """Retention of matched vs divergent segments, with a video-level interval."""
    videos = sorted({r["video_id"] for r in rows})
    index = {v: i for i, v in enumerate(videos)}
    # Columns: matched kept, matched all, divergent kept, divergent all.
    counts = np.zeros((len(videos), 4))
    for r in rows:
        col = 2 if r["filler_errors"] else 0
        counts[index[r["video_id"]], col] += r["id"] in kept
        counts[index[r["video_id"]], col + 1] += 1

    def rates(c):
        with np.errstate(divide="ignore", invalid="ignore"):
            return c[..., 0] / c[..., 1], c[..., 2] / c[..., 3]

    total = counts.sum(0)
    result = {
        "matched_segments": int(total[1]),
        "divergent_segments": int(total[3]),
    }
    if total[1] and total[3]:
        matched, divergent = rates(total)
        result |= {
            "matched_retention": float(matched),
            "divergent_retention": float(divergent),
            "difference": float(matched - divergent),
            "difference_ci95": bootstrap_ci(
                lambda w: np.subtract(*rates(w @ counts)),
                len(videos),
                resamples=resamples,
                seed=640,
            ),
        }
    return result


if __name__ == "__main__":
    raise SystemExit(main())
