"""Convenience top-level alias for :mod:`gradient_penalty`.

The canonical package name is ``gradient_penalty``.  This module exists so
verification scripts written around the shorter ``grad_penalty`` name can
import the same implementation.
"""

from gradient_penalty import *  # noqa: F401,F403
from gradient_penalty import (  # noqa: F401
    GradientPenaltyResult,
    GradientPenaltyTrainer,
    gradient_penalty,
    run_worker_gradient_penalty,
    stepwise_gradient_penalty,
)

__all__ = [
    "GradientPenaltyResult",
    "GradientPenaltyTrainer",
    "gradient_penalty",
    "run_worker_gradient_penalty",
    "stepwise_gradient_penalty",
]
