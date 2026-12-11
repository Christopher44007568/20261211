"""Hard-example focused class-balanced focal training."""

from .engine import (
    CaseByCaseBaseline,
    FocusAccumulator,
    FocalTrainingEngine,
    FocusPlan,
    build_class_stats,
    build_plan,
    evaluate_case,
    softmax,
)
from .model import (
    CaseContribution,
    ClassStat,
    FocusCase,
    FocusConfig,
    FocusReport,
    coerce_cases,
)
from .reference import centralized_reference

__all__ = [
    "CaseByCaseBaseline",
    "CaseContribution",
    "ClassStat",
    "FocusAccumulator",
    "FocalTrainingEngine",
    "FocusCase",
    "FocusConfig",
    "FocusPlan",
    "FocusReport",
    "build_class_stats",
    "build_plan",
    "centralized_reference",
    "coerce_cases",
    "evaluate_case",
    "softmax",
]
