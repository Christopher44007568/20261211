"""Exact, tie-aware distribution-free tolerance intervals.

The main entry point is :func:`tolerance_interval`.  For streaming or sharded
data, use :class:`ToleranceAccumulator`, whose retained state is a frequency
map keyed by distinct observed values.
"""

from .core import (
    ToleranceAccumulator,
    ToleranceIntervalError,
    ToleranceResult,
    tolerance_interval,
)

__all__ = [
    "ToleranceAccumulator",
    "ToleranceIntervalError",
    "ToleranceResult",
    "tolerance_interval",
]

__version__ = "0.1.0"
