"""Multi-worker deterministic low-precision matrix multiplication layer."""

from __future__ import annotations

import glob
import sys
from pathlib import Path


def _ensure_torch_path() -> None:
    try:
        import torch  # noqa: F401
        return
    except ImportError:
        pass

    candidates = [
        Path("/home/hj/.local/lib/python3.12/site-packages"),
        Path.home() / ".local" / "lib" / "python3.12" / "site-packages",
    ]
    candidates.extend(Path(path) for path in glob.glob("/home/*/.local/lib/python*/site-packages"))
    for candidate in candidates:
        if candidate.is_dir() and str(candidate) not in sys.path:
            sys.path.insert(0, str(candidate))


_ensure_torch_path()

from .benchmark import BenchmarkReport, run_benchmark  # noqa: E402
from .layer import (  # noqa: E402
    FP16SingleWorkerLinear,
    MultiWorkerLowPrecisionLinear,
    sharded_linear,
)
from .metrics import NUMERICAL_TOLERANCE, ErrorMetrics, compare_tensors  # noqa: E402
from .plan import Shard, ShardPlan, contiguous_plan, validate_order  # noqa: E402
from .precision import LowPrecisionConfig, tensor_status  # noqa: E402
from .reference import float_reference_linear, random_linear_pair  # noqa: E402
from .verification import LinearCaseResult, compare_linear_case  # noqa: E402
from .workers import InlineWorkerPool, ThreadWorkerPool, WorkerPool, create_worker_pool  # noqa: E402

__version__ = "1.0.0"

__all__ = [
    "BenchmarkReport",
    "ErrorMetrics",
    "FP16SingleWorkerLinear",
    "InlineWorkerPool",
    "LinearCaseResult",
    "LowPrecisionConfig",
    "MultiWorkerLowPrecisionLinear",
    "NUMERICAL_TOLERANCE",
    "Shard",
    "ShardPlan",
    "ThreadWorkerPool",
    "WorkerPool",
    "compare_linear_case",
    "compare_tensors",
    "contiguous_plan",
    "create_worker_pool",
    "float_reference_linear",
    "random_linear_pair",
    "run_benchmark",
    "sharded_linear",
    "tensor_status",
    "validate_order",
]
