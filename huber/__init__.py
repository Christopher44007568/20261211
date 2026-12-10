"""Huber-one: weighted one-dimensional Huber location estimator."""

from ._native import HuberError, native_version
from .api import (
    DEFAULT_CONFIDENCE,
    DEFAULT_MAX_ITERATIONS,
    DEFAULT_TOLERANCE,
    DEFAULT_TUNING,
    HuberEstimator,
    HuberResult,
    fit,
    fit_shards,
    merge_shards,
)
from .reference import fit_huber as reference_fit

__all__ = [
    "DEFAULT_CONFIDENCE",
    "DEFAULT_MAX_ITERATIONS",
    "DEFAULT_TOLERANCE",
    "DEFAULT_TUNING",
    "HuberError",
    "HuberEstimator",
    "HuberResult",
    "fit",
    "fit_shards",
    "merge_shards",
    "native_version",
    "reference_fit",
]

__version__ = "1.0.0"
