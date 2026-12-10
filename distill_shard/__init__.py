"""Deterministic, identity-preserving sharded knowledge distillation trainer."""

from __future__ import annotations

from .errors import (
    CheckpointError,
    DistillShardError,
    IdentityError,
    NumericalParityError,
    TeacherShardError,
    UnconfirmedTeacherError,
)
from .model import LayerGradients, MomentumSGD, TwoLayerStudent
from .shards import (
    DeliveryReceipt,
    ShardRoute,
    TeacherRegistry,
    TeacherShard,
    canonical_sample_order,
)
from .trainer import BatchResult, DistillationTrainer

__version__ = "0.1.0"

__all__ = [
    "BatchResult",
    "CheckpointError",
    "DeliveryReceipt",
    "DistillationTrainer",
    "DistillShardError",
    "IdentityError",
    "LayerGradients",
    "MomentumSGD",
    "NumericalParityError",
    "ShardRoute",
    "TeacherRegistry",
    "TeacherShard",
    "TeacherShardError",
    "TwoLayerStudent",
    "UnconfirmedTeacherError",
    "canonical_sample_order",
    "__version__",
]
