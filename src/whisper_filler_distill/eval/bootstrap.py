"""Paired cluster bootstrap over videos, on summed counts."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from whisper_filler_distill.eval.scorer import ScoreResult

FIELDS = (
    "content_errors",
    "content_ref_words",
    "verbatim_errors",
    "verbatim_ref_words",
    "filler_matches",
    "reference_fillers",
    "hypothesis_fillers",
    "filler_insertions",
)


def cluster_counts(
    results: list[ScoreResult], clusters: list[str], order: list[str]
) -> np.ndarray:
    """Sum counts per cluster; rows follow ``order``."""
    index = {c: i for i, c in enumerate(order)}
    out = np.zeros((len(order), len(FIELDS)))
    for r, c in zip(results, clusters, strict=True):
        out[index[c]] += [getattr(r, f) for f in FIELDS]
    return out


def metrics_from_counts(counts: np.ndarray) -> dict[str, np.ndarray]:
    """Corpus metrics from counts of shape (..., len(FIELDS)); 0/0 is nan."""
    c = {f: counts[..., i] for i, f in enumerate(FIELDS)}
    with np.errstate(divide="ignore", invalid="ignore"):
        return {
            "content_wer": c["content_errors"] / c["content_ref_words"],
            "verbatim_wer": c["verbatim_errors"] / c["verbatim_ref_words"],
            "filler_recall": c["filler_matches"] / c["reference_fillers"],
            "filler_precision": c["filler_matches"] / c["hypothesis_fillers"],
            "filler_f1": 2
            * c["filler_matches"]
            / (c["reference_fillers"] + c["hypothesis_fillers"]),
            "filler_insertions_per_100_words": 100
            * c["filler_insertions"]
            / c["verbatim_ref_words"],
        }


def bootstrap_ci(
    statistic: Callable[[np.ndarray], np.ndarray],
    n_clusters: int,
    *,
    resamples: int,
    seed: int,
) -> tuple[float, float]:
    """95% percentile interval.

    ``statistic`` maps cluster weights (resamples, n_clusters) to one value per
    resample. Using the same weights for both systems makes a delta paired.
    """
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(
        n_clusters, np.full(n_clusters, 1 / n_clusters), size=resamples
    )
    low, high = np.nanpercentile(statistic(weights), [2.5, 97.5])
    return float(low), float(high)


def paired_comparison(
    a: np.ndarray, b: np.ndarray, *, resamples: int = 10000, seed: int = 640
) -> dict[str, dict]:
    """Metrics of a and b and the delta b - a, each with a 95% interval."""
    if a.shape != b.shape:
        raise ValueError("systems must share the same clusters")
    point_a, point_b = metrics_from_counts(a.sum(0)), metrics_from_counts(b.sum(0))
    out = {}
    for name in point_a:
        stats = {
            "a": (point_a[name], lambda w, n=name: metrics_from_counts(w @ a)[n]),
            "b": (point_b[name], lambda w, n=name: metrics_from_counts(w @ b)[n]),
            "delta_b_minus_a": (
                point_b[name] - point_a[name],
                lambda w, n=name: (
                    metrics_from_counts(w @ b)[n] - metrics_from_counts(w @ a)[n]
                ),
            ),
        }
        out[name] = {
            key: {
                "value": float(value),
                "ci95": bootstrap_ci(fn, len(a), resamples=resamples, seed=seed),
            }
            for key, (value, fn) in stats.items()
        }
    return out
