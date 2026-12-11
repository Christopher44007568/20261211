"""Pairwise model preference evaluation with exact shard-safe aggregation."""

from .model import EvaluationReport, EvaluatorConfig, PairState
from .pipeline import analyze_records, evaluate_records, evaluate_shards, process_shard
from .reference import exact_batch_reference
from .statistics import wilson_interval

__version__ = "1.0.0"

__all__ = [
    "EvaluationReport",
    "EvaluatorConfig",
    "PairState",
    "analyze_records",
    "evaluate_records",
    "evaluate_shards",
    "process_shard",
    "exact_batch_reference",
    "wilson_interval",
    "__version__",
]
