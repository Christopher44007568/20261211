"""Exact NDCG and hit-rate aggregation for recommendation rankings."""

from .aggregator import RankingAggregator
from .core import (
    CandidateEntry,
    DuplicateCandidateConflict,
    RankingConfig,
    RankingMetricError,
    RankingRecord,
    RankingReport,
    UserMetric,
    aggregate_records,
    evaluate_records,
    evaluate_user_groups,
    gain_for_relevance,
    identity_sort_key,
    rank_user_metric,
)
from .reference import exact_evaluate_users, exact_user_metric

__version__ = "1.0.0"

__all__ = [
    "CandidateEntry",
    "DuplicateCandidateConflict",
    "RankingAggregator",
    "RankingConfig",
    "RankingMetricError",
    "RankingRecord",
    "RankingReport",
    "UserMetric",
    "aggregate_records",
    "evaluate_records",
    "evaluate_user_groups",
    "exact_evaluate_users",
    "exact_user_metric",
    "gain_for_relevance",
    "identity_sort_key",
    "rank_user_metric",
    "__version__",
]
