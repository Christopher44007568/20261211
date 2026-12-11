"""Public high-level entry point."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from .accumulator import EqualOpportunityAccumulator
from .metrics import evaluate


class GroupEqualOpportunity(EqualOpportunityAccumulator):
    """Streaming grouped TPR, FPR and equal-opportunity gap calculator."""

    def result(self) -> dict[str, Any]:
        return evaluate(self)


EqualOpportunityMetric = GroupEqualOpportunity


def analyze_records(
    records: Iterable[Any], *, columns: dict[str, str] | None = None
) -> dict[str, Any]:
    """Compute the report for one complete record iterable."""
    calculator = GroupEqualOpportunity()
    calculator.update(records, columns=columns)
    return calculator.result()
