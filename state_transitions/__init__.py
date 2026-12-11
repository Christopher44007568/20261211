"""Multi-state transition statistics with shard, mapping and recovery support."""

from .confidence import WilsonInterval, wilson_interval
from .counter import (
    Shard,
    Trajectory,
    TransitionCounter,
    compute_transitions,
)
from .errors import (
    CheckpointError,
    DuplicateShardError,
    InvalidCountError,
    InvalidStateError,
    MappingConflictError,
    MissingStateError,
    TransitionStatsError,
)
from .report import EdgeReport, TransitionReport
from .states import MISSING_POLICIES, apply_label_mapping, is_missing_value

__version__ = "1.0.0"

__all__ = [
    "MISSING_POLICIES",
    "Shard",
    "Trajectory",
    "TransitionCounter",
    "TransitionReport",
    "EdgeReport",
    "WilsonInterval",
    "apply_label_mapping",
    "compute_transitions",
    "is_missing_value",
    "wilson_interval",
    "TransitionStatsError",
    "MissingStateError",
    "InvalidStateError",
    "InvalidCountError",
    "MappingConflictError",
    "CheckpointError",
    "DuplicateShardError",
    "__version__",
]
