"""Monolithic exact reference (the "whole-machine" ground truth).

Pure-Python, O(T * S) space, one sample at a time.  Deliberately
straightforward and slow: it doubles as the per-sample speed baseline
that the streaming engine must beat by 1.5x.
"""

from __future__ import annotations

import math
from typing import Sequence

from .streams import Sample
from .transitions import extend_labels, skip_allowed

NEG_INF = float("-inf")


def _logaddexp(a: float, b: float) -> float:
    if a == NEG_INF:
        return b
    if b == NEG_INF:
        return a
    if a < b:
        a, b = b, a
    return a + math.log1p(math.exp(b - a))


def _logsumexp3(a: float, b: float, c: float) -> float:
    return _logaddexp(_logaddexp(a, b), c)


def _forward(logp: list[list[float]], ext: list[int], blank: int) -> list[list[float]]:
    T, S = len(logp), len(ext)
    alpha = [[NEG_INF] * S for _ in range(T)]
    alpha[0][0] = logp[0][ext[0]]
    if S > 1:
        alpha[0][1] = logp[0][ext[1]]
    for t in range(1, T):
        row, prev, emit = alpha[t], alpha[t - 1], logp[t]
        for s in range(S):
            acc = _logaddexp(prev[s], prev[s - 1] if s >= 1 else NEG_INF)
            if s >= 2 and skip_allowed(ext, s - 2, blank):
                acc = _logaddexp(acc, prev[s - 2])
            row[s] = emit[ext[s]] + acc
    return alpha


def _backward(logp: list[list[float]], ext: list[int], blank: int) -> list[list[float]]:
    T, S = len(logp), len(ext)
    beta = [[NEG_INF] * S for _ in range(T)]
    beta[T - 1][S - 1] = 0.0
    if S > 1:
        beta[T - 1][S - 2] = 0.0
    for t in range(T - 2, -1, -1):
        row, nxt, emit = beta[t], beta[t + 1], logp[t + 1]
        for s in range(S - 1, -1, -1):
            acc = emit[ext[s]] + nxt[s]
            if s + 1 < S:
                acc = _logaddexp(acc, emit[ext[s + 1]] + nxt[s + 1])
            if skip_allowed(ext, s, blank):
                acc = _logaddexp(acc, emit[ext[s + 2]] + nxt[s + 2])
            row[s] = acc
    return beta


def _log_likelihood(alpha_last: list[float]) -> float:
    S = len(alpha_last)
    if S == 1:
        return alpha_last[0]
    return _logaddexp(alpha_last[S - 1], alpha_last[S - 2])


def candidate_stats(
    logp: list[list[float]], labels: Sequence[int], blank: int, n_classes: int
) -> tuple[float, list[list[float]], float]:
    """Exact (score, per-frame derivative, sequence norm) for one path."""
    ext = extend_labels(labels, blank)
    alpha = _forward(logp, ext, blank)
    beta = _backward(logp, ext, blank)
    ll = _log_likelihood(alpha[-1])
    T, S, C = len(logp), len(ext), n_classes
    deriv = [[0.0] * C for _ in range(T)]
    for t in range(T):
        for s in range(S):
            post = alpha[t][s] + beta[t][s] - ll
            if post != NEG_INF:
                deriv[t][ext[s]] += math.exp(post)
    norm = math.sqrt(sum(v * v for row in deriv for v in row))
    return ll, deriv, norm


def process_sample(sample: Sample, blank: int = 0) -> dict:
    """Consume one sample exactly once; return exact per-path stats."""
    frames = [list(map(float, f)) for f in sample.frames]
    teacher = list(sample.teacher)
    n_classes = len(frames[0]) if frames else 0
    out = {"sample_id": sample.sample_id, "teacher": teacher, "paths": {}}
    for cand in sample.candidates:
        labels = list(cand.labels)
        score, deriv, norm = candidate_stats(frames, labels, blank, n_classes)
        out["paths"][cand.path_id] = {
            "labels": labels,
            "score": score,
            "deriv": deriv,
            "norm": norm,
        }
    return out
