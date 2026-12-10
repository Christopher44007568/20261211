"""Deterministic, worker-safe gradient penalty for critic training.

The package implements the WGAN-GP term

    z = alpha * real + (1 - alpha) * fake
    g = d/dz critic(z)
    GP = coefficient * mean_i ((||g_i||_2 - target) ** 2)

The main entry point is :func:`gradient_penalty`.  It returns the penalty
value, the first higher-order input gradients, and the parameter gradients
from the second reverse pass.  :func:`stepwise_gradient_penalty` is the
independent per-sample reference used by the acceptance and benchmark gates.
"""

from .benchmark import benchmark_report, measure_memory_ratio, measure_performance
from .core import (
    GradientPenaltyResult,
    apply_parameter_gradients,
    batched_gradient_penalty,
    gradient_penalty,
    stepwise_gradient_penalty,
)
from .interpolation import (
    DEFAULT_SEED,
    InterpolationPlan,
    Shard,
    canonical_alpha,
    make_shards,
    make_interpolation,
)
from .models import MLPCritic
from .trainer import GradientPenaltyTrainer
from .workers import WorkerShardResult, run_worker_gradient_penalty

__version__ = "1.0.0"

__all__ = [
    "DEFAULT_SEED",
    "GradientPenaltyResult",
    "GradientPenaltyTrainer",
    "InterpolationPlan",
    "MLPCritic",
    "Shard",
    "WorkerShardResult",
    "apply_parameter_gradients",
    "batched_gradient_penalty",
    "benchmark_report",
    "canonical_alpha",
    "gradient_penalty",
    "make_interpolation",
    "make_shards",
    "measure_memory_ratio",
    "measure_performance",
    "run_worker_gradient_penalty",
    "stepwise_gradient_penalty",
]
