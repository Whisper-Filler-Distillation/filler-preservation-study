"""Frozen in-house filler-aware ASR scorer."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

from whisper_filler_distill.data.references import DEFAULT_FILLERS
from whisper_filler_distill.eval.normalizer import whisper_english_normalize

TOKEN_RE = re.compile(r"[A-Za-z0-9']+|[^\s]")


@dataclass(frozen=True)
class ScoreResult:
    content_wer: float
    verbatim_wer: float
    filler_precision: float
    filler_recall: float
    filler_f1: float
    filler_insertions: int
    filler_deletions: int
    filler_substitutions: int
    reference_fillers: int
    hypothesis_fillers: int


def tokenize(text: str) -> list[str]:
    return [token.lower() for token in TOKEN_RE.findall(text)]


def _edit_counts(reference: list[str], hypothesis: list[str]) -> tuple[int, int, int, int]:
    """Return substitutions, deletions, insertions, and reference length."""
    n, m = len(reference), len(hypothesis)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    back = [[None] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
        back[i][0] = "del"
    for j in range(1, m + 1):
        dp[0][j] = j
        back[0][j] = "ins"
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            costs = []
            if reference[i - 1] == hypothesis[j - 1]:
                costs.append((dp[i - 1][j - 1], "ok"))
            else:
                costs.append((dp[i - 1][j - 1] + 1, "sub"))
            costs.append((dp[i - 1][j] + 1, "del"))
            costs.append((dp[i][j - 1] + 1, "ins"))
            best_cost, best_op = min(costs, key=lambda item: item[0])
            dp[i][j] = best_cost
            back[i][j] = best_op

    i, j = n, m
    subs = dels = inns = 0
    while i > 0 or j > 0:
        op = back[i][j]
        if op == "ok":
            i -= 1
            j -= 1
        elif op == "sub":
            subs += 1
            i -= 1
            j -= 1
        elif op == "del":
            dels += 1
            i -= 1
        elif op == "ins":
            inns += 1
            j -= 1
        else:
            break
    return subs, dels, inns, n


def wer(reference: str, hypothesis: str) -> float:
    ref_tokens = tokenize(reference)
    hyp_tokens = tokenize(hypothesis)
    if not ref_tokens:
        return 0.0 if not hyp_tokens else 1.0
    subs, dels, inns, n = _edit_counts(ref_tokens, hyp_tokens)
    return (subs + dels + inns) / n


def _filler_tokens(text: str, lexicon: set[str]) -> list[str]:
    return [token for token in tokenize(text) if token in lexicon]


def score_transcripts(
    reference: str,
    hypothesis: str,
    *,
    lexicon: set[str] | None = None,
) -> ScoreResult:
    lexicon = {item.lower() for item in (lexicon or DEFAULT_FILLERS)}
    content_ref = whisper_english_normalize(reference)
    content_hyp = whisper_english_normalize(hypothesis)
    verbatim_wer = wer(reference, hypothesis)
    content_wer = wer(content_ref, content_hyp)

    ref_fillers = _filler_tokens(reference, lexicon)
    hyp_fillers = _filler_tokens(hypothesis, lexicon)
    ref_counts = Counter(ref_fillers)
    hyp_counts = Counter(hyp_fillers)

    substitutions = 0
    deletions = 0
    insertions = 0
    # Bag-of-types alignment for filler events.
    types = set(ref_counts) | set(hyp_counts)
    matched = 0
    for filler in types:
        common = min(ref_counts[filler], hyp_counts[filler])
        matched += common
        if hyp_counts[filler] > ref_counts[filler]:
            insertions += hyp_counts[filler] - ref_counts[filler]
        if ref_counts[filler] > hyp_counts[filler]:
            deletions += ref_counts[filler] - hyp_counts[filler]
    # Remaining mismatches across different filler types count as substitutions
    # when both sides still have leftovers after exact-type matches.
    leftover_ref = sum(ref_counts.values()) - matched
    leftover_hyp = sum(hyp_counts.values()) - matched
    substitutions = min(leftover_ref, leftover_hyp)
    deletions = leftover_ref - substitutions
    insertions = leftover_hyp - substitutions

    precision = matched / len(hyp_fillers) if hyp_fillers else 0.0
    recall = matched / len(ref_fillers) if ref_fillers else 0.0
    f1 = (
        0.0
        if precision + recall == 0
        else 2 * precision * recall / (precision + recall)
    )
    return ScoreResult(
        content_wer=content_wer,
        verbatim_wer=verbatim_wer,
        filler_precision=precision,
        filler_recall=recall,
        filler_f1=f1,
        filler_insertions=insertions,
        filler_deletions=deletions,
        filler_substitutions=substitutions,
        reference_fillers=len(ref_fillers),
        hypothesis_fillers=len(hyp_fillers),
    )
