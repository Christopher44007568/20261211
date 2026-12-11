"""DCGN: deterministic distributed channel-group normalization.

The package provides explicit channel-group identities, mergeable family
statistics, fused affine forward/backward summaries, node-shard coordination,
checkpoint recovery, and an independent whole-machine reference.
"""

from .checkpoint import CheckpointStore
from .distributed import DistributedGroupNorm, NodeRuntime, build_nodes, make_node_from_global
from .errors import (
    CheckpointError,
    DCGNError,
    KernelError,
    NumericalGateError,
    PlanError,
    TopologyError,
)
from .model import (
    AffineGradients,
    AffineParameters,
    BatchResult,
    FamilyStats,
    GroupPlan,
    GroupSpec,
    ShardSpec,
    balanced_intervals,
    sample_partition,
    spatial_partition,
    topology_fingerprint,
    validate_partition,
)
from .reference import ReferenceResult, compare_batch_result, whole_machine_reference

__version__ = "1.0.0"

__all__ = [
    "AffineGradients",
    "AffineParameters",
    "BatchResult",
    "CheckpointStore",
    "DCGNError",
    "DistributedGroupNorm",
    "FamilyStats",
    "GroupPlan",
    "GroupSpec",
    "KernelError",
    "NodeRuntime",
    "NumericalGateError",
    "PlanError",
    "ReferenceResult",
    "ShardSpec",
    "TopologyError",
    "balanced_intervals",
    "build_nodes",
    "compare_batch_result",
    "make_node_from_global",
    "sample_partition",
    "spatial_partition",
    "topology_fingerprint",
    "validate_partition",
    "whole_machine_reference",
]
