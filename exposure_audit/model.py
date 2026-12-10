from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping, Sequence


class Status(str, Enum):
    """Stable per-position and window status codes."""

    OK = "ok"
    EMPTY_EXPOSURE = "empty_exposure"
    ZERO_PROPENSITY = "zero_propensity"
    ZERO_WEIGHT = "zero_propensity_weight"
    INVALID_WEIGHT = "invalid_weight"
    NO_OPPORTUNITY = "no_opportunity"
    MISSING_OUTCOME = "missing_outcome"
    NO_DATA = "no_data"
    PARTIAL_EMPTY_EXPOSURE = "partial_empty_exposure"


_POSITION_KEYS = ("position", "pos", "rank", "position_id")
_TIME_MS_KEYS = ("timestamp_ms", "time_ms", "event_time_ms", "ts_ms")
_TIME_KEYS = ("timestamp", "time", "event_time", "ts")
_EXPOSED_KEYS = ("exposed", "is_exposed", "shown", "displayed", "is_displayed")
_LABEL_KEYS = ("label", "click", "clicked", "outcome", "reward", "conversion", "y")
_EVENT_ID_KEYS = ("event_id", "event_uuid", "id")
_REQUEST_ID_KEYS = ("request_id", "req_id", "request", "request_uuid")
_ITEM_ID_KEYS = ("item_id", "item", "doc_id", "candidate_id", "item_uuid")


def _first(mapping: Mapping[str, Any], keys: Sequence[str]) -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return None


def _as_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be an integer, got boolean")
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{field_name} must be finite")
        return int(math.floor(value))
    if isinstance(value, str):
        text = value.strip()
        if not text:
            raise ValueError(f"{field_name} is empty")
        try:
            return int(text)
        except ValueError:
            try:
                return int(math.floor(float(text)))
            except ValueError as exc:
                raise ValueError(f"{field_name} is not an integer: {value!r}") from exc
    raise ValueError(f"{field_name} has unsupported type {type(value).__name__}")


def _as_optional_float(value: Any, field_name: str) -> float | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        result = float(value)
    elif isinstance(value, str):
        text = value.strip().lower()
        if text in {"", "null", "none", "na", "n/a"}:
            return None
        result = float(text)
    else:
        raise ValueError(f"{field_name} has unsupported type {type(value).__name__}")
    if not math.isfinite(result):
        raise ValueError(f"{field_name} must be finite, got {value!r}")
    return result


def _as_optional_bool(value: Any) -> bool | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"true", "t", "1", "yes", "y", "exposed", "shown", "displayed"}:
            return True
        if text in {"false", "f", "0", "no", "n", "not_exposed", "hidden"}:
            return False
    raise ValueError(f"invalid exposed flag: {value!r}")


@dataclass(frozen=True, slots=True)
class AuditEvent:
    """One request-position slot or one actual exposure observation.

    Canonical tuple order is ``(position, timestamp_ms, exposed, label,
    event_id, request_id, item_id)``.  Mapping and object inputs use the
    accepted aliases below.
    """

    position: int
    timestamp_ms: int
    exposed: bool = True
    label: float | None = None
    event_id: str | int | None = None
    request_id: str | int | None = None
    item_id: str | int | None = None

    @classmethod
    def coerce(cls, value: Any, time_unit: str = "ms") -> "AuditEvent":
        if isinstance(value, AuditEvent):
            return value

        if isinstance(value, Mapping):
            position = _as_int(_first(value, _POSITION_KEYS), "position")
            time_value = _first(value, _TIME_MS_KEYS)
            if time_value is None:
                time_value = _first(value, _TIME_KEYS)
                timestamp_ms = _to_ms(time_value, time_unit)
            else:
                timestamp_ms = _as_int(time_value, "timestamp_ms")

            exposed = _as_optional_bool(_first(value, _EXPOSED_KEYS))
            if exposed is None:
                # A record that reaches the exposure stream without an
                # explicit flag is itself an exposure.
                exposed = True
            label = _as_optional_float(_first(value, _LABEL_KEYS), "label")
            event_id = _first(value, _EVENT_ID_KEYS)
            request_id = _first(value, _REQUEST_ID_KEYS)
            item_id = _first(value, _ITEM_ID_KEYS)
            return cls(
                position=position,
                timestamp_ms=timestamp_ms,
                exposed=exposed,
                label=label,
                event_id=event_id,
                request_id=request_id,
                item_id=item_id,
            )

        if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            if len(value) < 2:
                raise ValueError("tuple event requires at least position and timestamp")
            position = _as_int(value[0], "position")
            timestamp_ms = _as_int(value[1], "timestamp_ms")
            exposed = _as_optional_bool(value[2]) if len(value) > 2 else None
            if exposed is None:
                exposed = True
            label = _as_optional_float(value[3], "label") if len(value) > 3 else None
            event_id = value[4] if len(value) > 4 else None
            request_id = value[5] if len(value) > 5 else None
            item_id = value[6] if len(value) > 6 else None
            return cls(
                position,
                timestamp_ms,
                exposed,
                label,
                event_id,
                request_id,
                item_id,
            )

        raise TypeError(f"unsupported event type {type(value).__name__}")

    def dedupe_key(self) -> tuple[Any, ...]:
        if self.event_id is not None:
            return ("event-id", self.event_id)
        if self.request_id is not None:
            return ("request-position", self.request_id, self.position, self.item_id)
        return (
            "canonical",
            self.position,
            self.timestamp_ms,
            self.exposed,
            self.label,
            self.item_id,
        )


def _to_ms(value: Any, time_unit: str) -> int:
    raw = _as_optional_float(value, "timestamp")
    if raw is None:
        raise ValueError("timestamp is required")
    if time_unit == "ms":
        return int(math.floor(raw))
    if time_unit == "s":
        return int(math.floor(raw * 1000.0))
    if time_unit == "us":
        return int(math.floor(raw / 1000.0))
    raise ValueError(f"unsupported time_unit {time_unit!r}")


def coerce_event(value: Any, time_unit: str = "ms") -> AuditEvent:
    return AuditEvent.coerce(value, time_unit=time_unit)


@dataclass(frozen=True, slots=True)
class AuditConfig:
    """Configuration for window alignment and propensity construction."""

    window_ms: int | None = None
    slide_ms: int | None = None
    bucket_ms: int | None = None
    time_unit: str = "ms"
    weight_source: str = "estimated"
    propensities: Mapping[int, float] = field(default_factory=dict)
    weights: Mapping[int, float] = field(default_factory=dict)
    require_complete_labels: bool = True

    def __post_init__(self) -> None:
        if self.window_ms is not None and self.window_ms <= 0:
            raise ValueError("window_ms must be positive")
        if self.slide_ms is not None and self.slide_ms <= 0:
            raise ValueError("slide_ms must be positive")
        if self.window_ms is not None and self.slide_ms is not None and self.slide_ms > self.window_ms:
            raise ValueError("slide_ms must not exceed window_ms for overlapping windows")
        if self.bucket_ms is not None and self.bucket_ms <= 0:
            raise ValueError("bucket_ms must be positive")
        if self.time_unit not in {"ms", "s", "us"}:
            raise ValueError("time_unit must be 'ms', 's', or 'us'")
        if self.weight_source not in {"estimated", "propensity", "weight"}:
            raise ValueError("weight_source must be estimated, propensity, or weight")
        for position, propensity in self.propensities.items():
            if not isinstance(position, int) or isinstance(position, bool) or position < 0:
                raise ValueError("propensity keys must be non-negative integer positions")
            if not math.isfinite(propensity) or not 0.0 <= propensity <= 1.0:
                raise ValueError(f"propensity for position {position} must be in [0, 1]")
        for position, weight in self.weights.items():
            if not isinstance(position, int) or isinstance(position, bool) or position < 0:
                raise ValueError("weight keys must be non-negative integer positions")
            if not math.isfinite(weight) or weight < 0.0:
                raise ValueError(f"weight for position {position} must be finite and non-negative")

    @property
    def effective_bucket_ms(self) -> int:
        if self.bucket_ms is not None:
            return self.bucket_ms
        if self.window_ms is None:
            return 1_000
        slide = self.slide_ms or self.window_ms
        return math.gcd(self.window_ms, slide)


@dataclass(slots=True)
class PositionReport:
    position: int
    status: str
    opportunities: int
    exposures: int
    labeled_exposures: int
    missing_labels: int
    label_sum: float
    observed_exposure_rate: float | None
    exposure_share: float | None
    propensity: float | None
    propensity_weight: float | None
    raw_metric: float | None
    position_outcome_rate: float | None
    weighted_positive_sum: float | None
    weighted_exposure_sum: float | None
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "position": self.position,
            "status": self.status,
            "opportunities": self.opportunities,
            "exposures": self.exposures,
            "labeled_exposures": self.labeled_exposures,
            "missing_labels": self.missing_labels,
            "label_sum": self.label_sum,
            "observed_exposure_rate": self.observed_exposure_rate,
            "exposure_share": self.exposure_share,
            "propensity": self.propensity,
            "propensity_weight": self.propensity_weight,
            "raw_metric": self.raw_metric,
            "position_outcome_rate": self.position_outcome_rate,
            "weighted_positive_sum": self.weighted_positive_sum,
            "weighted_exposure_sum": self.weighted_exposure_sum,
            "detail": self.detail,
        }


@dataclass(slots=True)
class WindowReport:
    start_ms: int | None
    end_ms: int | None
    status: str
    positions: dict[int, PositionReport]
    total_opportunities: int
    total_exposures: int
    total_labeled_exposures: int
    total_missing_labels: int
    total_label_sum: float
    raw_metric: float | None
    ips_corrected_metric: float | None
    self_normalized_ips_metric: float | None
    partial_corrected_metric: float | None
    partial_self_normalized_metric: float | None
    label_coverage: float | None
    unique_events: int
    duplicate_events: int
    ignored_unexposed_labels: int
    empty_positions: list[int] = field(default_factory=list)
    zero_weight_positions: list[int] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "start_ms": self.start_ms,
            "end_ms": self.end_ms,
            "status": self.status,
            "positions": {str(position): report.to_dict() for position, report in sorted(self.positions.items())},
            "total_opportunities": self.total_opportunities,
            "total_exposures": self.total_exposures,
            "total_labeled_exposures": self.total_labeled_exposures,
            "total_missing_labels": self.total_missing_labels,
            "total_label_sum": self.total_label_sum,
            "raw_metric": self.raw_metric,
            "ips_corrected_metric": self.ips_corrected_metric,
            "self_normalized_ips_metric": self.self_normalized_ips_metric,
            "partial_corrected_metric": self.partial_corrected_metric,
            "partial_self_normalized_metric": self.partial_self_normalized_metric,
            "label_coverage": self.label_coverage,
            "unique_events": self.unique_events,
            "duplicate_events": self.duplicate_events,
            "ignored_unexposed_labels": self.ignored_unexposed_labels,
            "empty_positions": self.empty_positions,
            "zero_weight_positions": self.zero_weight_positions,
        }
