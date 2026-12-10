"""advbind: identity-bound adversarial training across re-sharded workers."""

from __future__ import annotations

from ._runtime import ensure_site_packages, ensure_torch

ensure_site_packages()

from .binding import BindingError, StepBindingAudit, verify_step_binding  # noqa: E402
from .identity import deterministic_signs, tensor_digest  # noqa: E402
from .model import ModelSpec, build_model, make_dataset  # noqa: E402
from .plan import ShardPlan, make_shard_plan, validate_partition  # noqa: E402
from .trainer import (  # noqa: E402
    TrainingConfig,
    TrainingEngine,
    create_worker_pool,
    run_training,
    write_report,
)
from .worker import ShardResult, ShardTask, run_shard_task  # noqa: E402

__version__ = "1.0.0"

__all__ = [
    "BindingError",
    "ModelSpec",
    "ShardPlan",
    "ShardResult",
    "ShardTask",
    "StepBindingAudit",
    "TrainingConfig",
    "TrainingEngine",
    "build_model",
    "create_worker_pool",
    "deterministic_signs",
    "ensure_site_packages",
    "ensure_torch",
    "make_dataset",
    "make_shard_plan",
    "run_shard_task",
    "run_training",
    "tensor_digest",
    "validate_partition",
    "verify_step_binding",
    "write_report",
]
