"""Public result objects for cumulative-incidence curves."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .sorting import time_sort_key


STATUS_OK = "ok"
STATUS_EMPTY = "empty"
STATUS_CENSORED_TYPE = "censored_type"
STATUS_NO_DATA = "no_data"


@dataclass(frozen=True)
class CurvePoint:
    """One step on a cause-specific CIF curve."""

    time: Any
    value: float
    increment: float
    event_count: int
    at_risk: int
    survival_before: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "time": self.time,
            "value": self.value,
            "increment": self.increment,
            "event_count": self.event_count,
            "at_risk": self.at_risk,
            "survival_before": self.survival_before,
        }


@dataclass
class Curve:
    """A step curve for one event cause.

    ``times`` and ``values`` contain only times at which this cause had at
    least one event. The curve is post-event right-continuous at those times.
    """

    cause: Any
    status: str
    times: list[Any] = field(default_factory=list)
    values: list[float] = field(default_factory=list)
    increments: list[float] = field(default_factory=list)
    event_counts: list[int] = field(default_factory=list)
    at_risk: list[int] = field(default_factory=list)
    survival_before: list[float] = field(default_factory=list)
    points: list[CurvePoint] = field(default_factory=list)
    total_events: int = 0
    _keys: list[tuple[Any, ...]] = field(default_factory=list, repr=False, compare=False)

    def at(self, time: Any) -> float:
        """Return the curve value after all events at ``time``."""
        if not self.values:
            return 0.0
        key = time_sort_key(time)
        low, high = 0, len(self._keys)
        while low < high:
            mid = (low + high) // 2
            if self._keys[mid] <= key:
                low = mid + 1
            else:
                high = mid
        index = low - 1
        return self.values[index] if index >= 0 else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "cause": self.cause,
            "status": self.status,
            "total_events": self.total_events,
            "times": list(self.times),
            "values": list(self.values),
            "increments": list(self.increments),
            "event_counts": list(self.event_counts),
            "at_risk": list(self.at_risk),
            "points": [point.to_dict() for point in self.points],
        }


@dataclass
class CIFReport:
    """Complete competing-risk result aligned to common event times."""

    n_subjects: int
    event_count: int
    censor_count: int
    event_types: list[Any]
    times: list[Any]
    all_times: list[Any]
    at_risk: list[int]
    event_counts_total: list[int]
    censor_counts: list[int]
    survival_after: list[float]
    overall_risk: list[float]
    stacked_risk: list[float]
    cause_values: dict[Any, list[float]]
    cause_increments: dict[Any, list[float]]
    cause_event_counts: dict[Any, list[int]]
    curves: dict[Any, Curve]
    tie_groups: list[dict[str, Any]]
    overlap_pairs: list[dict[str, Any]]
    conservation: dict[str, float | bool]
    convention: dict[str, Any]
    censor_labels: frozenset[Any] = field(default_factory=frozenset, repr=False)

    def curve(self, cause: Any) -> Curve:
        """Return a cause curve, including explicit empty-state curves."""
        if cause in self.curves:
            return self.curves[cause]
        if cause in self.censor_labels:
            return Curve(cause=cause, status=STATUS_CENSORED_TYPE)
        return Curve(cause=cause, status=STATUS_EMPTY)

    def value_at(self, cause: Any, time: Any) -> float:
        return self.curve(cause).at(time)

    def overall_at(self, time: Any) -> float:
        if not self.overall_risk:
            return 0.0
        keys = [time_sort_key(t) for t in self.times]
        key = time_sort_key(time)
        low, high = 0, len(keys)
        while low < high:
            mid = (low + high) // 2
            if keys[mid] <= key:
                low = mid + 1
            else:
                high = mid
        index = low - 1
        return self.overall_risk[index] if index >= 0 else 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "n_subjects": self.n_subjects,
            "event_count": self.event_count,
            "censor_count": self.censor_count,
            "event_types": list(self.event_types),
            "times": list(self.times),
            "all_times": list(self.all_times),
            "at_risk": list(self.at_risk),
            "event_counts_total": list(self.event_counts_total),
            "censor_counts": list(self.censor_counts),
            "survival_after": list(self.survival_after),
            "overall_risk": list(self.overall_risk),
            "stacked_risk": list(self.stacked_risk),
            "cause_values": {str(cause): list(values) for cause, values in self.cause_values.items()},
            "cause_increments": {
                str(cause): list(values) for cause, values in self.cause_increments.items()
            },
            "cause_event_counts": {
                str(cause): list(values) for cause, values in self.cause_event_counts.items()
            },
            "curves": {str(cause): curve.to_dict() for cause, curve in self.curves.items()},
            "tie_groups": list(self.tie_groups),
            "overlap_pairs": list(self.overlap_pairs),
            "conservation": dict(self.conservation),
            "convention": dict(self.convention),
        }

    def to_json(self, indent: int | None = 2) -> str:
        import json

        return json.dumps(
            self.as_dict(),
            ensure_ascii=False,
            indent=indent,
            allow_nan=False,
            default=str,
        )
