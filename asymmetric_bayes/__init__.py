"""Fixed-state asymmetric-cost Bayesian decision maker."""

from .costs import BinaryCosts, SwitchPoint
from .decision import (
    AsymmetricBayesianDecision,
    DecisionResult,
    EvidenceAccumulator,
    ShardSummary,
    merge_shards,
)
from .evidence import EvidenceRecord, parse_evidence
from .errors import (
    BayesDecisionError,
    DuplicateShardError,
    InvalidCostError,
    InvalidEvidenceError,
)
from .reference import DecimalDecisionReference, fixed_order_dataset

__version__ = "1.0.0"

__all__ = [
    "AsymmetricBayesianDecision",
    "BayesDecisionError",
    "BinaryCosts",
    "DecisionResult",
    "DecimalDecisionReference",
    "DuplicateShardError",
    "EvidenceAccumulator",
    "EvidenceRecord",
    "InvalidCostError",
    "InvalidEvidenceError",
    "ShardSummary",
    "SwitchPoint",
    "fixed_order_dataset",
    "merge_shards",
    "parse_evidence",
]
