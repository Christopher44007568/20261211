"""Grouped equal-opportunity metrics with explicit empty-denominator states."""

from .accumulator import EqualOpportunityAccumulator
from .api import EqualOpportunityMetric, GroupEqualOpportunity, analyze_records
from .errors import (
    EqualOpportunityError,
    GroupTypeError,
    InvalidLabelError,
    MissingGroupError,
)
from .metrics import evaluate

__version__ = "1.0.0"

__all__ = [
    "EqualOpportunityAccumulator",
    "EqualOpportunityMetric",
    "GroupEqualOpportunity",
    "analyze_records",
    "evaluate",
    "EqualOpportunityError",
    "GroupTypeError",
    "InvalidLabelError",
    "MissingGroupError",
    "__version__",
]
