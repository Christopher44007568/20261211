"""Deterministic blocked-matrix preconditioner for sparse shard training."""

from __future__ import annotations

from ._runtime import ensure_numpy_path

ensure_numpy_path()

from .checkpoint import load_optimizer_checkpoint, save_optimizer_checkpoint  # noqa: E402
from .layout import BlockLayout, contiguous_layout  # noqa: E402
from .matrix import BlockPreconditioner  # noqa: E402
from .optimizer import (  # noqa: E402
    BlockPreconditionedOptimizer,
    OrdinaryClippingPath,
    StepResult,
)
from .runtime import ShardRuntime  # noqa: E402
from .schedules import ConstantSchedule, StepSchedule  # noqa: E402
from .sparse import SparseBlockShard, collect_sparse_shards, dense_to_sparse_shards  # noqa: E402
from .trajectory import (  # noqa: E402
    BlockQuadraticProblem,
    run_high_precision_oracle,
    run_package_trajectory,
    trace_max_abs_error,
)

__version__ = "0.1.0"

__all__ = [
    "BlockLayout",
    "contiguous_layout",
    "BlockPreconditioner",
    "BlockPreconditionedOptimizer",
    "OrdinaryClippingPath",
    "StepResult",
    "ShardRuntime",
    "StepSchedule",
    "ConstantSchedule",
    "SparseBlockShard",
    "collect_sparse_shards",
    "dense_to_sparse_shards",
    "BlockQuadraticProblem",
    "run_high_precision_oracle",
    "run_package_trajectory",
    "trace_max_abs_error",
    "save_optimizer_checkpoint",
    "load_optimizer_checkpoint",
    "__version__",
]
