"""Competing-risk cumulative incidence component.

The package provides a sparse streaming accumulator and an Aalen-Johansen
report. It has no third-party runtime dependencies.
"""

from .accumulator import (
    DEFAULT_CENSOR_LABELS,
    CompetingRiskAccumulator,
)
from .engine import build_report, compute_cif
from .errors import CompetingRiskError, DataValidationError, EmptyEventTypeError
from .model import CIFReport, Curve, CurvePoint
from .reference import exact_reference

__version__ = "1.0.0"

__all__ = [
    "CIFReport",
    "Curve",
    "CurvePoint",
    "CompetingRiskAccumulator",
    "CompetingRiskError",
    "DataValidationError",
    "DEFAULT_CENSOR_LABELS",
    "EmptyEventTypeError",
    "build_report",
    "compute_cif",
    "exact_reference",
    "__version__",
]
