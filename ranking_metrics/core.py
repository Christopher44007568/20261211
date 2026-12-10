"""Exact ranking semantics and metric calculation.

The public contract is deliberately small:

* Candidate identity is ``(user_id, candidate_id)``.
* Candidates are ordered by ``(score descending, candidate identity ascending)``.
* NDCG uses the same canonical order for DCG and a relevance-only descending
  order for IDCG.
* Every unique candidate is retained. There is no top-k sketch unless the
  caller explicitly configures ``k``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from collections.abc import Iterable, Mapping, Sequence
from typing import Any


class RankingMetricError(ValueError):
    """Raised when ranking input or configuration is invalid."""


class DuplicateCandidateConflict(RankingMetricError):
    """Raised when one candidate identity receives inconsistent payloads."""


_USER_KEYS = (
    "user_id",
    "userId",
    "user",
    "uid",
    "userid",
)
_CANDIDATE_KEYS = (
    "candidate_id",
    "candidateId",
    "candidate",
    "item_id",
    "itemId",
    "item",
    "doc_id",
    "document_id",
    "doc",
)
_SCORE_KEYS = (
    "score",
    "ranking_score",
    "rank_score",
    "model_score",
    "pred_score",
    "prediction_score",
    "logit",
)
_RELEVANCE_KEYS = (
    "relevance",
    "relevance_grade",
    "rel",
    "grade",
    "rating",
    "label",
    "y_true",
    "target",
)


@dataclass(frozen=True)
class RankingConfig:
    """Configuration for canonical ranking and macro-user aggregation.

    ``k=None`` evaluates the complete ranking. An explicit positive ``k``
    computes standard ``NDCG@k`` and ``HitRate@k``. The ideal denominator uses
    the top ``k`` gains from the complete candidate set.
    """

    k: int | None = None
    gain_policy: str = "exponential"
    tie_break: str = "candidate_id"
    missing_relevance_gain: float = 0.0
    empty_user_policy: str = "include_zero"
    zero_ideal_ndcg: float = 0.0
    duplicate_conflict: str = "ignore"

    def __post_init__(self) -> None:
        if self.k is not None and (
            not isinstance(self.k, int) or isinstance(self.k, bool) or self.k <= 0
        ):
            raise RankingMetricError("k must be a positive integer or None")
        if self.gain_policy not in ("exponential", "linear"):
            raise RankingMetricError("gain_policy must be 'exponential' or 'linear'")
        if self.tie_break != "candidate_id":
            raise RankingMetricError("Only the deterministic candidate_id tie break is supported")
        if self.empty_user_policy not in ("include_zero", "exclude"):
            raise RankingMetricError("empty_user_policy must be 'include_zero' or 'exclude'")
        if self.duplicate_conflict not in ("ignore", "error", "canonical"):
            raise RankingMetricError("duplicate_conflict must be ignore, error, or canonical")
        if not math.isfinite(self.missing_relevance_gain):
            raise RankingMetricError("missing_relevance_gain must be finite")
        if not math.isfinite(self.zero_ideal_ndcg):
            raise RankingMetricError("zero_ideal_ndcg must be finite")


@dataclass(slots=True)
class CandidateEntry:
    """Deduplicated candidate state. Identity is the dictionary key as well."""

    candidate_id: Any
    score: float
    relevance: float | None
    occurrences: int = 1


@dataclass(frozen=True, slots=True)
class RankedCandidate:
    rank: int
    candidate_id: Any
    score: float
    relevance: float | None
    gain: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "candidate_id": self.candidate_id,
            "score": self.score,
            "relevance": self.relevance,
            "gain": self.gain,
        }


@dataclass(frozen=True, slots=True)
class UserMetric:
    user_id: Any
    candidate_count: int
    unique_candidate_count: int
    duplicate_observations: int
    labeled_candidate_count: int
    positive_relevance_count: int
    ranked_candidates: tuple[RankedCandidate, ...]
    dcg: float
    idcg: float
    ndcg: float | None
    hit_rate: float | None
    effective: bool
    exclusion_reason: str | None

    def to_dict(self, include_ranking: bool = False) -> dict[str, Any]:
        result: dict[str, Any] = {
            "user_id": self.user_id,
            "candidate_count": self.candidate_count,
            "unique_candidate_count": self.unique_candidate_count,
            "duplicate_observations": self.duplicate_observations,
            "labeled_candidate_count": self.labeled_candidate_count,
            "positive_relevance_count": self.positive_relevance_count,
            "dcg": self.dcg,
            "idcg": self.idcg,
            "ndcg": self.ndcg,
            "hit_rate": self.hit_rate,
            "effective": self.effective,
            "exclusion_reason": self.exclusion_reason,
        }
        if include_ranking:
            result["ranked_candidates"] = [item.to_dict() for item in self.ranked_candidates]
        return result


@dataclass
class RankingReport:
    config: RankingConfig
    user_metrics: dict[Any, UserMetric]
    total_observations: int
    duplicate_observations: int
    unique_candidates: int
    empty_user_count: int
    effective_user_count: int
    mean_ndcg: float | None
    mean_hit_rate: float | None
    include_ranking: bool = False

    @property
    def user_count(self) -> int:
        return len(self.user_metrics)

    def to_dict(self, include_ranking: bool | None = None) -> dict[str, Any]:
        should_include_ranking = (
            self.include_ranking if include_ranking is None else include_ranking
        )
        return {
            "schema": "ranking-metrics/1",
            "config": {
                "k": self.config.k,
                "gain_policy": self.config.gain_policy,
                "tie_break": self.config.tie_break,
                "missing_relevance_gain": self.config.missing_relevance_gain,
                "empty_user_policy": self.config.empty_user_policy,
                "zero_ideal_ndcg": self.config.zero_ideal_ndcg,
                "duplicate_conflict": self.config.duplicate_conflict,
            },
            "user_count": len(self.user_metrics),
            "empty_user_count": self.empty_user_count,
            "effective_user_count": self.effective_user_count,
            "total_observations": self.total_observations,
            "duplicate_observations": self.duplicate_observations,
            "unique_candidates": self.unique_candidates,
            "mean_ndcg": self.mean_ndcg,
            "mean_hit_rate": self.mean_hit_rate,
            "user_metrics": {
                str(user_id): metric.to_dict(include_ranking=should_include_ranking)
                for user_id, metric in self.user_metrics.items()
            },
        }


def _finite_float(value: Any, field_name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise RankingMetricError(f"{field_name} must be numeric, got {value!r}") from exc
    if not math.isfinite(result):
        raise RankingMetricError(f"{field_name} must be finite, got {value!r}")
    return result


def _optional_relevance(value: Any) -> float | None:
    if value is None or value == "":
        return None
    return _finite_float(value, "relevance")


def _first_mapping_value(mapping: Mapping[Any, Any], keys: Sequence[str]) -> Any:
    for key in keys:
        try:
            return mapping[key]
        except KeyError:
            pass
    lowered = {str(key).lower(): value for key, value in mapping.items()}
    for key in keys:
        if key.lower() in lowered:
            return lowered[key.lower()]
    return None


def _first_object_value(obj: Any, keys: Sequence[str]) -> Any:
    for key in keys:
        if hasattr(obj, key):
            return getattr(obj, key)
    return None


def identity_sort_key(candidate_id: Any) -> tuple[Any, ...]:
    """Return a total, order-independent key for candidate identities.

    Numeric IDs keep numeric order. Strings and bytes keep lexical order.
    Other hashable identities use their stable representation after a type
    class tag. The tag only makes mixed identity types total.
    """
    if isinstance(candidate_id, (int, float)) and not isinstance(candidate_id, bool):
        return (0, candidate_id)
    if isinstance(candidate_id, bool):
        return (0, int(candidate_id))
    if isinstance(candidate_id, str):
        return (1, candidate_id)
    if isinstance(candidate_id, bytes):
        return (2, candidate_id)
    return (3, repr(candidate_id))


def gain_for_relevance(relevance: float | None, config: RankingConfig) -> float:
    if relevance is None:
        return config.missing_relevance_gain
    if config.gain_policy == "linear":
        return relevance
    return math.pow(2.0, relevance) - 1.0


def normalize_record(record: Any) -> tuple[Any, Any, float, float | None]:
    """Normalize one flat candidate event to ``(user_id, candidate_id, score, rel)``."""
    if isinstance(record, RankingRecord):
        return (
            record.user_id,
            record.candidate_id,
            _finite_float(record.score, "score"),
            _optional_relevance(record.relevance),
        )
    if isinstance(record, Mapping):
        user_id = _first_mapping_value(record, _USER_KEYS)
        candidate_id = _first_mapping_value(record, _CANDIDATE_KEYS)
        score = _first_mapping_value(record, _SCORE_KEYS)
        relevance = _first_mapping_value(record, _RELEVANCE_KEYS)
    elif isinstance(record, (tuple, list)):
        if len(record) == 3:
            user_id, candidate_id, score = record
            relevance = None
        elif len(record) >= 4:
            user_id, candidate_id, score, relevance = record[:4]
        else:
            raise RankingMetricError("tuple records must be (user_id, candidate_id, score[, relevance])")
    else:
        user_id = _first_object_value(record, _USER_KEYS)
        candidate_id = _first_object_value(record, _CANDIDATE_KEYS)
        score = _first_object_value(record, _SCORE_KEYS)
        relevance = _first_object_value(record, _RELEVANCE_KEYS)

    if user_id is None:
        raise RankingMetricError(f"record is missing user_id: {record!r}")
    if candidate_id is None:
        raise RankingMetricError(f"record is missing candidate_id: {record!r}")
    if score is None:
        raise RankingMetricError(f"record is missing score: {record!r}")
    return user_id, candidate_id, _finite_float(score, "score"), _optional_relevance(relevance)


def normalize_candidate(candidate: Any) -> tuple[Any, float, float | None]:
    """Normalize a candidate inside an already identified user."""
    if isinstance(candidate, (tuple, list)):
        if len(candidate) == 2:
            candidate_id, score = candidate
            relevance = None
        elif len(candidate) >= 3:
            candidate_id, score, relevance = candidate[:3]
        else:
            raise RankingMetricError("candidate tuples must be (candidate_id, score[, relevance])")
    elif isinstance(candidate, Mapping):
        candidate_id = _first_mapping_value(candidate, _CANDIDATE_KEYS)
        score = _first_mapping_value(candidate, _SCORE_KEYS)
        relevance = _first_mapping_value(candidate, _RELEVANCE_KEYS)
    else:
        candidate_id = _first_object_value(candidate, _CANDIDATE_KEYS)
        score = _first_object_value(candidate, _SCORE_KEYS)
        relevance = _first_object_value(candidate, _RELEVANCE_KEYS)

    if candidate_id is None:
        raise RankingMetricError(f"candidate is missing candidate_id: {candidate!r}")
    if score is None:
        raise RankingMetricError(f"candidate is missing score: {candidate!r}")
    return candidate_id, _finite_float(score, "score"), _optional_relevance(relevance)


@dataclass(frozen=True, slots=True)
class RankingRecord:
    user_id: Any
    candidate_id: Any
    score: float
    relevance: float | None = None


def _conflict_key(entry: CandidateEntry) -> tuple[bool, float, float]:
    relevance = entry.relevance
    return (
        relevance is not None,
        relevance if relevance is not None else -math.inf,
        entry.score,
    )


def add_candidate_entry(
    candidates: dict[Any, CandidateEntry],
    candidate_id: Any,
    score: float,
    relevance: float | None,
    config: RankingConfig,
    occurrences: int = 1,
) -> None:
    """Add one observation to a user's identity-keyed candidate map."""
    existing = candidates.get(candidate_id)
    if existing is None:
        candidates[candidate_id] = CandidateEntry(
            candidate_id=candidate_id,
            score=score,
            relevance=relevance,
            occurrences=occurrences,
        )
        return

    existing.occurrences += occurrences
    if existing.score == score and existing.relevance == relevance:
        return

    if config.duplicate_conflict == "error":
        raise DuplicateCandidateConflict(
            f"conflicting payload for candidate {candidate_id!r}: "
            f"existing=(score={existing.score!r}, relevance={existing.relevance!r}), "
            f"incoming=(score={score!r}, relevance={relevance!r})"
        )
    if config.duplicate_conflict == "canonical":
        incoming = CandidateEntry(candidate_id, score, relevance, occurrences)
        chosen = max((existing, incoming), key=_conflict_key)
        existing.score = chosen.score
        existing.relevance = chosen.relevance


def rank_user_metric(
    user_id: Any,
    candidates: Mapping[Any, CandidateEntry] | Iterable[tuple[Any, float, float | None]],
    config: RankingConfig,
    keep_ranking: bool = True,
) -> UserMetric:
    """Compute the exact canonical ranking and both metrics for one user."""
    if isinstance(candidates, Mapping):
        entries = [
            (entry.candidate_id, entry.score, entry.relevance)
            for entry in candidates.values()
        ]
        occurrence_total = sum(entry.occurrences for entry in candidates.values())
    else:
        entries = list(candidates)
        occurrence_total = len(entries)

    unique_count = len(entries)
    duplicate_observations = max(0, occurrence_total - unique_count)
    labeled_count = sum(1 for _, _, relevance in entries if relevance is not None)
    positive_count = sum(1 for _, _, relevance in entries if relevance is not None and relevance > 0)

    if unique_count == 0:
        if config.empty_user_policy == "include_zero":
            return UserMetric(
                user_id=user_id,
                candidate_count=0,
                unique_candidate_count=0,
                duplicate_observations=0,
                labeled_candidate_count=0,
                positive_relevance_count=0,
                ranked_candidates=(),
                dcg=0.0,
                idcg=0.0,
                ndcg=0.0,
                hit_rate=0.0,
                effective=True,
                exclusion_reason=None,
            )
        return UserMetric(
            user_id=user_id,
            candidate_count=0,
            unique_candidate_count=0,
            duplicate_observations=0,
            labeled_candidate_count=0,
            positive_relevance_count=0,
            ranked_candidates=(),
            dcg=0.0,
            idcg=0.0,
            ndcg=None,
            hit_rate=None,
            effective=False,
            exclusion_reason="empty_user",
        )

    try:
        ordered = sorted(entries, key=lambda item: (-item[1], item[0]))
    except TypeError:
        ordered = sorted(
            entries,
            key=lambda item: (-item[1], identity_sort_key(item[0])),
        )

    discounts = [1.0 / math.log2(position + 1) for position in range(1, unique_count + 1)]
    ranked: list[RankedCandidate] = [] if keep_ranking else []
    gains: list[float] = []
    for position, (candidate_id, score, relevance) in enumerate(ordered, start=1):
        gain = gain_for_relevance(relevance, config)
        gains.append(gain)
        if keep_ranking:
            ranked.append(
                RankedCandidate(
                    rank=position,
                    candidate_id=candidate_id,
                    score=score,
                    relevance=relevance,
                    gain=gain,
                )
            )

    cutoff = unique_count if config.k is None else min(config.k, unique_count)
    dcg = math.fsum(gains[position - 1] * discounts[position - 1] for position in range(1, cutoff + 1))

    ideal_gains = sorted(gains, reverse=True)
    if config.k is not None:
        ideal_gains = ideal_gains[: config.k]
    idcg = math.fsum(
        gain * discounts[position - 1]
        for position, gain in enumerate(ideal_gains, start=1)
    )

    hit_rate = 1.0 if any(gain > 0.0 for gain in gains[:cutoff]) else 0.0
    if idcg == 0.0:
        ndcg = config.zero_ideal_ndcg
    else:
        ndcg = dcg / idcg

    return UserMetric(
        user_id=user_id,
        candidate_count=occurrence_total,
        unique_candidate_count=unique_count,
        duplicate_observations=duplicate_observations,
        labeled_candidate_count=labeled_count,
        positive_relevance_count=positive_count,
        ranked_candidates=tuple(ranked) if keep_ranking else (),
        dcg=dcg,
        idcg=idcg,
        ndcg=ndcg,
        hit_rate=hit_rate,
        effective=True,
        exclusion_reason=None,
    )


def build_report_from_groups(
    groups: Mapping[Any, dict[Any, CandidateEntry]],
    config: RankingConfig,
    include_ranking: bool = False,
) -> RankingReport:
    """Build a report from identity-keyed per-user candidate maps."""
    user_metrics: dict[Any, UserMetric] = {}
    total_observations = 0
    unique_candidates = 0
    empty_user_count = 0

    for user_id in sorted(groups, key=identity_sort_key):
        candidates = groups[user_id]
        metric = rank_user_metric(
            user_id,
            candidates,
            config,
            keep_ranking=include_ranking,
        )
        user_metrics[user_id] = metric
        total_observations += metric.candidate_count
        unique_candidates += len(candidates)
        if not candidates:
            empty_user_count += 1

    duplicate_observations = total_observations - unique_candidates
    effective_metrics = [metric for metric in user_metrics.values() if metric.effective]
    ndcg_values = [metric.ndcg for metric in effective_metrics if metric.ndcg is not None]
    hit_values = [metric.hit_rate for metric in effective_metrics if metric.hit_rate is not None]

    mean_ndcg = math.fsum(ndcg_values) / len(ndcg_values) if ndcg_values else None
    mean_hit_rate = math.fsum(hit_values) / len(hit_values) if hit_values else None

    return RankingReport(
        config=config,
        user_metrics=user_metrics,
        total_observations=total_observations,
        duplicate_observations=duplicate_observations,
        unique_candidates=unique_candidates,
        empty_user_count=empty_user_count,
        effective_user_count=len(effective_metrics),
        mean_ndcg=mean_ndcg,
        mean_hit_rate=mean_hit_rate,
        include_ranking=include_ranking,
    )


def evaluate_records(
    records: Iterable[Any],
    config: RankingConfig | None = None,
    empty_users: Iterable[Any] = (),
    include_ranking: bool = False,
) -> RankingReport:
    """Evaluate flat candidate records in one exact batch."""
    ranking_config = config or RankingConfig()
    ranking_config.__post_init__()
    groups: dict[Any, dict[Any, CandidateEntry]] = {}

    for user_id in empty_users:
        groups.setdefault(user_id, {})

    for record in records:
        user_id, candidate_id, score, relevance = normalize_record(record)
        candidates = groups.get(user_id)
        if candidates is None:
            candidates = {}
            groups[user_id] = candidates
        add_candidate_entry(
            candidates,
            candidate_id,
            score,
            relevance,
            ranking_config,
        )

    return build_report_from_groups(
        groups,
        ranking_config,
        include_ranking=include_ranking,
    )


def aggregate_records(
    records: Iterable[Any],
    config: RankingConfig | None = None,
    empty_users: Iterable[Any] = (),
    include_ranking: bool = False,
) -> RankingReport:
    """Alias for :func:`evaluate_records`."""
    return evaluate_records(
        records,
        config=config,
        empty_users=empty_users,
        include_ranking=include_ranking,
    )


def evaluate_user_groups(
    users: Mapping[Any, Iterable[Any]],
    config: RankingConfig | None = None,
    include_ranking: bool = False,
) -> RankingReport:
    """Evaluate grouped input ``{user_id: [candidate_id, score, relevance, ...]}``.

    An empty candidate sequence is an explicit empty-user sample according to
    the configured ``empty_user_policy``.
    """
    ranking_config = config or RankingConfig()
    groups: dict[Any, dict[Any, CandidateEntry]] = {}

    for user_id, candidates in users.items():
        candidate_map = groups.setdefault(user_id, {})
        for candidate in candidates:
            candidate_id, score, relevance = normalize_candidate(candidate)
            add_candidate_entry(
                candidate_map,
                candidate_id,
                score,
                relevance,
                ranking_config,
            )

    return build_report_from_groups(
        groups,
        ranking_config,
        include_ranking=include_ranking,
    )
