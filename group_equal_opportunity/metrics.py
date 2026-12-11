"""Rate and gap calculations over additive confusion-table counts."""

from __future__ import annotations

from typing import Any

from .accumulator import EqualOpportunityAccumulator

OK = "ok"
ZERO_POSITIVE = "zero_positive"
ZERO_NEGATIVE = "zero_negative"
ZERO_POSITIVE_AND_NEGATIVE = "zero_positive_and_negative"


def safe_ratio(numerator: int, denominator: int) -> float | None:
    if denominator == 0:
        return None
    return numerator / denominator


def group_status(positive_total: int, negative_total: int) -> str:
    if positive_total == 0 and negative_total == 0:
        return ZERO_POSITIVE_AND_NEGATIVE
    if positive_total == 0:
        return ZERO_POSITIVE
    if negative_total == 0:
        return ZERO_NEGATIVE
    return OK


def build_group_report(group: Any, cell: list[int]) -> dict[str, Any]:
    true_negative, false_positive, false_negative, true_positive = cell
    positive_total = true_positive + false_negative
    negative_total = false_positive + true_negative
    tpr = safe_ratio(true_positive, positive_total)
    fpr = safe_ratio(false_positive, negative_total)
    status = group_status(positive_total, negative_total)

    return {
        "group": group,
        "counts": {
            "true_negative": true_negative,
            "false_positive": false_positive,
            "false_negative": false_negative,
            "true_positive": true_positive,
        },
        "positive_total": positive_total,
        "negative_total": negative_total,
        "support": sum(cell),
        "true_positive_rate": tpr,
        "false_positive_rate": fpr,
        "status": status,
        "undefined_denominators": [
            name
            for name, denominator in (
                ("true_positive_rate", positive_total),
                ("false_positive_rate", negative_total),
            )
            if denominator == 0
        ],
    }


def rate_gap(reports: list[dict[str, Any]], rate_name: str) -> tuple[float | None, str]:
    denominator_name = "positive_total" if rate_name == "true_positive_rate" else "negative_total"
    rates = [report[rate_name] for report in reports if report[denominator_name] > 0]
    if len(rates) < 2:
        return None, f"undefined_{rate_name}_gap"
    return max(rates) - min(rates), "ok"


def evaluate(accumulator: EqualOpportunityAccumulator) -> dict[str, Any]:
    """Build a deterministic, JSON-safe report from the accumulator state."""
    reports = [
        build_group_report(group, accumulator.counts[group])
        for group in sorted(accumulator.counts, key=lambda value: repr(value))
    ]

    tpr_gap, tpr_gap_status = rate_gap(reports, "true_positive_rate")
    fpr_gap, fpr_gap_status = rate_gap(reports, "false_positive_rate")

    defined_gaps = [gap for gap in (tpr_gap, fpr_gap) if gap is not None]
    if defined_gaps:
        max_gap = max(defined_gaps)
        max_gap_status = "ok"
    else:
        max_gap = None
        max_gap_status = "undefined_max_gap"

    status_counts: dict[str, int] = {}
    for report in reports:
        status_counts[report["status"]] = status_counts.get(report["status"], 0) + 1

    return {
        "record_count": accumulator.record_count,
        "group_count": accumulator.group_count,
        "groups": reports,
        "tpr_gap": tpr_gap,
        "fpr_gap": fpr_gap,
        "max_gap": max_gap,
        "gap_status": {
            "true_positive_rate": tpr_gap_status,
            "false_positive_rate": fpr_gap_status,
            "max_gap": max_gap_status,
        },
        "status_counts": status_counts,
    }
