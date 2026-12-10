"""Independent straightforward reference used by differential tests.

This implementation deliberately operates on grouped ``(candidate_id, score,
relevance)`` tuples and uses ordinary loops. It is the oracle for the optimized
aggregator and the canonical core implementation.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence


def _identity_key(candidate_id: Any) -> tuple[Any, ...]:
    if isinstance(candidate_id, (int, float)) and not isinstance(candidate_id, bool):
        return (0, candidate_id)
    if isinstance(candidate_id, bool):
        return (0, int(candidate_id))
    if isinstance(candidate_id, str):
        return (1, candidate_id)
    if isinstance(candidate_id, bytes):
        return (2, candidate_id)
    return (3, repr(candidate_id))


def _gain(relevance: float | None, policy: str) -> float:
    if relevance is None:
        return 0.0
    if policy == "linear":
        return float(relevance)
    return 2.0 ** float(relevance) - 1.0


def exact_user_metric(
    candidates: Sequence[tuple[Any, float, float | None]],
    k: int | None = None,
    gain_policy: str = "exponential",
) -> dict[str, Any]:
    """Compute one user's metric with explicit deduplication and sorting."""
    unique: dict[Any, tuple[float, float | None]] = {}
    duplicate_rows = 0
    for candidate_id, score, relevance in candidates:
        score_value = float(score)
        relevance_value = None if relevance is None else float(relevance)
        if candidate_id in unique:
            duplicate_rows += 1
            continue
        unique[candidate_id] = (score_value, relevance_value)

    if not unique:
        return {
            "candidate_count": 0,
            "unique_candidate_count": 0,
            "duplicate_observations": duplicate_rows,
            "ndcg": 0.0,
            "hit_rate": 0.0,
            "dcg": 0.0,
            "idcg": 0.0,
            "ranked_ids": [],
            "effective": True,
        }

    ordered = sorted(
        unique.items(),
        key=lambda item: (-item[1][0], _identity_key(item[0])),
    )
    ranked_ids = [candidate_id for candidate_id, _ in ordered]
    gains = [_gain(relevance, gain_policy) for _, (_, relevance) in ordered]

    cutoff = len(ordered) if k is None else min(k, len(ordered))
    dcg = 0.0
    for position in range(1, cutoff + 1):
        dcg += gains[position - 1] / math.log2(position + 1)

    ideal_gains = sorted(gains, reverse=True)[:cutoff]
    idcg = 0.0
    for position, gain in enumerate(ideal_gains, start=1):
        idcg += gain / math.log2(position + 1)

    hit_rate = 1.0 if any(gain > 0.0 for gain in gains[:cutoff]) else 0.0
    ndcg = 0.0 if idcg == 0.0 else dcg / idcg

    return {
        "candidate_count": len(candidates),
        "unique_candidate_count": len(unique),
        "duplicate_observations": duplicate_rows,
        "ndcg": ndcg,
        "hit_rate": hit_rate,
        "dcg": dcg,
        "idcg": idcg,
        "ranked_ids": ranked_ids,
        "effective": True,
    }


def exact_evaluate_users(
    users: Mapping[Any, Sequence[tuple[Any, float, float | None]]],
    k: int | None = None,
    gain_policy: str = "exponential",
    include_empty_users: bool = True,
) -> dict[str, Any]:
    """Compute the macro-user mean using a direct whole-batch reference."""
    user_metrics: dict[Any, dict[str, Any]] = {}
    ndcg_values: list[float] = []
    hit_values: list[float] = []
    total_observations = 0
    unique_candidates = 0
    empty_users = 0

    for user_id in sorted(users, key=_identity_key):
        candidates = list(users[user_id])
        metric = exact_user_metric(candidates, k=k, gain_policy=gain_policy)
        user_metrics[user_id] = metric
        total_observations += metric["candidate_count"]
        unique_candidates += metric["unique_candidate_count"]
        if not candidates:
            empty_users += 1
            if not include_empty_users:
                metric["effective"] = False
                metric["ndcg"] = None
                metric["hit_rate"] = None
                continue
        ndcg_values.append(metric["ndcg"])
        hit_values.append(metric["hit_rate"])

    effective_count = len(ndcg_values)
    return {
        "user_metrics": user_metrics,
        "effective_user_count": effective_count,
        "empty_user_count": empty_users,
        "total_observations": total_observations,
        "duplicate_observations": total_observations - unique_candidates,
        "unique_candidates": unique_candidates,
        "mean_ndcg": sum(ndcg_values) / effective_count if effective_count else None,
        "mean_hit_rate": sum(hit_values) / effective_count if effective_count else None,
    }
