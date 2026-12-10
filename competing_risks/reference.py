"""Independent exact-reference implementation for differential tests.

The reference uses ``Fraction`` and recomputes each risk set directly from
the raw rows. It is intentionally separate from the sparse accumulator's
incremental risk-set maintenance.
"""

from __future__ import annotations
from fractions import Fraction
from typing import Any, Iterable, Mapping

from .sorting import time_sort_key, type_sort_key


REFERENCE_CENSOR_WORDS = {
    "0",
    "censor",
    "censored",
    "censoring",
    "lost",
    "lost_to_followup",
    "withdrawn",
}


def is_reference_censor(label: Any) -> bool:
    if label is None or label == "":
        return True
    if isinstance(label, bool):
        return not label
    if isinstance(label, (int, float)):
        return label == 0
    if isinstance(label, str):
        return label.strip().lower() in REFERENCE_CENSOR_WORDS
    return False


def normalize_reference_row(row: Any) -> tuple[Any, Any, bool]:
    if isinstance(row, Mapping):
        time = row.get("time", row.get("t", row.get("event_time")))
        kind = row.get("event_type", row.get("cause", row.get("type", row.get("event"))))
        flag = row.get("event_observed", row.get("observed", row.get("event_flag")))
        censored = row.get("censored", row.get("censor"))
        if censored is True or flag is False:
            return time, kind, True
        if flag is True:
            return time, kind, False
        return time, kind, is_reference_censor(kind)
    return row[0], row[1], is_reference_censor(row[1])


def exact_reference(records: Iterable[Any]) -> dict[str, Any]:
    """Return float CIF curves computed with exact rational intermediates."""
    rows = [normalize_reference_row(row) for row in records]
    event_times = sorted(
        {time for time, _, censored in rows if not censored},
        key=time_sort_key,
    )
    causes = sorted(
        {kind for _, kind, censored in rows if not censored},
        key=type_sort_key,
    )

    cumulative = {cause: Fraction(0, 1) for cause in causes}
    survival = Fraction(1, 1)
    aligned_times: list[Any] = []
    overall: list[float] = []
    cause_values: dict[Any, list[float]] = {cause: [] for cause in causes}

    for time in event_times:
        time_key = time_sort_key(time)
        risk_set = sum(1 for row_time, _, _ in rows if time_sort_key(row_time) >= time_key)
        counts = {cause: 0 for cause in causes}
        for row_time, kind, censored in rows:
            if row_time == time and not censored and kind in counts:
                counts[kind] += 1
        total_events = sum(counts.values())

        if risk_set <= 0:
            raise ZeroDivisionError("reference risk set is empty")

        for cause in causes:
            cumulative[cause] += survival * Fraction(counts[cause], risk_set)
            cause_values[cause].append(float(cumulative[cause]))

        survival *= Fraction(risk_set - total_events, risk_set)
        aligned_times.append(time)
        overall.append(float(1 - survival))

    return {
        "times": aligned_times,
        "causes": causes,
        "overall_risk": overall,
        "cause_values": cause_values,
        "n_subjects": len(rows),
    }
