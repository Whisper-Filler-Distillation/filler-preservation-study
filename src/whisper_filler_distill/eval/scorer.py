"""Frozen in-house filler-aware ASR scorer.

Segment scores keep raw counts so that corpus metrics can be micro-averaged
with ``aggregate``. Averaging per-segment WER or recall over segments weights
short segments too heavily and is not used for reported numbers.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from whisper_filler_distill.eval.normalizer import (
    ScorerConfig,
    content_normalize,
    load_scorer_config,
    verbatim_normalize,
)


@dataclass(frozen=True)
class ScoreResult:
    content_wer: float
    verbatim_wer: float
    filler_precision: float | None  # None when the hypothesis has no fillers
    filler_recall: float | None  # None when the reference has no fillers
    filler_f1: float | None  # None when neither side has fillers
    filler_insertions: int
    filler_deletions: int
    filler_substitutions: int
    reference_fillers: int
    hypothesis_fillers: int
    filler_matches: int
    content_errors: int
    content_ref_words: int
    verbatim_errors: int
    verbatim_ref_words: int


def tokenize(text: str) -> list[str]:
    """Split already-normalized text into words."""
    return text.split()


def align(
    reference: list[str], hypothesis: list[str]
) -> list[tuple[str, str | None, str | None]]:
    """Levenshtein alignment as (op, ref_word, hyp_word); op in ok/sub/del/ins."""
    n, m = len(reference), len(hypothesis)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    back: list[list[str | None]] = [[None] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
        back[i][0] = "del"
    for j in range(1, m + 1):
        dp[0][j] = j
        back[0][j] = "ins"
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            same = reference[i - 1] == hypothesis[j - 1]
            costs = [
                (dp[i - 1][j - 1] + (0 if same else 1), "ok" if same else "sub"),
                (dp[i - 1][j] + 1, "del"),
                (dp[i][j - 1] + 1, "ins"),
            ]
            dp[i][j], back[i][j] = min(costs, key=lambda item: item[0])

    ops: list[tuple[str, str | None, str | None]] = []
    i, j = n, m
    while i > 0 or j > 0:
        op = back[i][j]
        if op in ("ok", "sub"):
            ops.append((op, reference[i - 1], hypothesis[j - 1]))
            i, j = i - 1, j - 1
        elif op == "del":
            ops.append((op, reference[i - 1], None))
            i -= 1
        else:
            ops.append(("ins", None, hypothesis[j - 1]))
            j -= 1
    ops.reverse()
    return ops


def _errors(reference: list[str], hypothesis: list[str]) -> int:
    return sum(op != "ok" for op, _, _ in align(reference, hypothesis))


def _rate(errors: int, ref_words: int, hyp_words: int) -> float:
    if ref_words:
        return errors / ref_words
    return 0.0 if not hyp_words else 1.0


def wer(reference: str, hypothesis: str) -> float:
    """WER on already-normalized strings."""
    ref, hyp = tokenize(reference), tokenize(hypothesis)
    return _rate(_errors(ref, hyp), len(ref), len(hyp))


def _match_by_count(ref: list[str], hyp: list[str]) -> tuple[int, int, int, int]:
    ref_counts, hyp_counts = Counter(ref), Counter(hyp)
    matched = sum(min(ref_counts[t], hyp_counts[t]) for t in ref_counts)
    left_ref, left_hyp = len(ref) - matched, len(hyp) - matched
    subs = min(left_ref, left_hyp)
    return matched, subs, left_ref - subs, left_hyp - subs


def _match_by_alignment(
    ops: list[tuple[str, str | None, str | None]], types: frozenset[str]
) -> tuple[int, int, int, int]:
    matched = subs = dels = ins = 0
    for op, r, h in ops:
        r_filler, h_filler = r in types, h in types
        if op == "ok" and r_filler:
            matched += 1
        elif op == "sub" and r_filler and h_filler:
            subs += 1
        else:
            dels += r_filler
            ins += h_filler
    return matched, subs, dels, ins


def _prf(
    matched: int, n_ref: int, n_hyp: int
) -> tuple[float | None, float | None, float | None]:
    precision = matched / n_hyp if n_hyp else None
    recall = matched / n_ref if n_ref else None
    if not n_ref and not n_hyp:
        return precision, recall, None
    p, r = precision or 0.0, recall or 0.0
    return precision, recall, (2 * p * r / (p + r) if p + r else 0.0)


def score_transcripts(
    reference: str,
    hypothesis: str,
    *,
    config: ScorerConfig | None = None,
) -> ScoreResult:
    """Score one segment. Both sides may be raw text (cased, punctuated)."""
    config = config or load_scorer_config()
    types = config.filler_types

    content_ref = tokenize(content_normalize(reference, config))
    content_hyp = tokenize(content_normalize(hypothesis, config))
    verb_ref = tokenize(verbatim_normalize(reference, config))
    verb_hyp = tokenize(verbatim_normalize(hypothesis, config))

    content_errors = _errors(content_ref, content_hyp)
    verb_ops = align(verb_ref, verb_hyp)
    verbatim_errors = sum(op != "ok" for op, _, _ in verb_ops)

    ref_fillers = [t for t in verb_ref if t in types]
    hyp_fillers = [t for t in verb_hyp if t in types]
    if config.filler_matching == "alignment":
        matched, subs, dels, ins = _match_by_alignment(verb_ops, types)
    else:
        matched, subs, dels, ins = _match_by_count(ref_fillers, hyp_fillers)
    precision, recall, f1 = _prf(matched, len(ref_fillers), len(hyp_fillers))

    return ScoreResult(
        content_wer=_rate(content_errors, len(content_ref), len(content_hyp)),
        verbatim_wer=_rate(verbatim_errors, len(verb_ref), len(verb_hyp)),
        filler_precision=precision,
        filler_recall=recall,
        filler_f1=f1,
        filler_insertions=ins,
        filler_deletions=dels,
        filler_substitutions=subs,
        reference_fillers=len(ref_fillers),
        hypothesis_fillers=len(hyp_fillers),
        filler_matches=matched,
        content_errors=content_errors,
        content_ref_words=len(content_ref),
        verbatim_errors=verbatim_errors,
        verbatim_ref_words=len(verb_ref),
    )


def aggregate(results: Iterable[ScoreResult]) -> dict[str, float | None]:
    """Corpus metrics from summed counts (micro average)."""
    results = list(results)
    total = Counter()
    for r in results:
        for field in (
            "filler_matches",
            "reference_fillers",
            "hypothesis_fillers",
            "filler_insertions",
            "filler_deletions",
            "filler_substitutions",
            "content_errors",
            "content_ref_words",
            "verbatim_errors",
            "verbatim_ref_words",
        ):
            total[field] += getattr(r, field)
    precision, recall, f1 = _prf(
        total["filler_matches"], total["reference_fillers"], total["hypothesis_fillers"]
    )
    return {
        "segments": float(len(results)),
        "content_wer": (
            total["content_errors"] / total["content_ref_words"]
            if total["content_ref_words"]
            else None
        ),
        "verbatim_wer": (
            total["verbatim_errors"] / total["verbatim_ref_words"]
            if total["verbatim_ref_words"]
            else None
        ),
        "filler_precision": precision,
        "filler_recall": recall,
        "filler_f1": f1,
        "filler_insertions": float(total["filler_insertions"]),
        "filler_deletions": float(total["filler_deletions"]),
        "filler_substitutions": float(total["filler_substitutions"]),
        "reference_fillers": float(total["reference_fillers"]),
        "hypothesis_fillers": float(total["hypothesis_fillers"]),
    }
