from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

from .model import (
    AuditConfig,
    AuditEvent,
    PositionReport,
    Status,
    WindowReport,
    coerce_event,
)


_BUCKET_OPPORTUNITIES = 0
_BUCKET_EXPOSURES = 1
_BUCKET_LABEL_SUM = 2
_BUCKET_LABELED = 3
_BUCKET_MISSING_LABELS = 4
_BUCKET_IGNORED_LABELS = 5


@dataclass(slots=True)
class _PositionState:
    buckets: dict[int, list[float]]

    def __init__(self) -> None:
        self.buckets: dict[int, list[float]] = {}

    def bucket(self, index: int) -> list[float]:
        counts = self.buckets.get(index)
        if counts is None:
            counts = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            self.buckets[index] = counts
        return counts


class ExposureAuditor:
    """Streaming position exposure auditor with event-time buckets.

    The aggregation state is keyed only by active display positions and a
    fixed aligned bucket grid.  Each bucket stores integer counts and one
    label sum.  An idempotency ledger prevents repeated event identities from
    being counted twice.  The ledger is intentionally separate from the
    position statistics because exact retries can carry arbitrary event IDs.
    """

    def __init__(self, config: AuditConfig | Mapping[str, Any] | None = None) -> None:
        if config is None:
            self.config = AuditConfig()
        elif isinstance(config, AuditConfig):
            self.config = config
        else:
            self.config = AuditConfig(**dict(config))
        self._bucket_ms = self.config.effective_bucket_ms
        self._positions: dict[int, _PositionState] = {}
        self._declared_positions: set[int] = set()
        self._seen: set[tuple[Any, ...]] = set()
        self._duplicate_buckets: dict[int, int] = {}
        self.total_events = 0
        self.duplicate_events = 0
        self.ignored_unexposed_labels = 0

    def declare_position(self, position: int) -> None:
        if not isinstance(position, int) or isinstance(position, bool) or position < 0:
            raise ValueError("position must be a non-negative integer")
        self._positions.setdefault(position, _PositionState())
        self._declared_positions.add(position)

    def declare_positions(self, positions: Iterable[int]) -> None:
        for position in positions:
            self.declare_position(position)

    def reset(self) -> None:
        self._positions.clear()
        self._declared_positions.clear()
        self._seen.clear()
        self._duplicate_buckets.clear()
        self.total_events = 0
        self.duplicate_events = 0
        self.ignored_unexposed_labels = 0

    def update(self, event: AuditEvent | Mapping[str, Any] | Any) -> bool:
        """Process one event.

        Returns ``True`` when the event contributed and ``False`` when it was
        an exact duplicate.
        """
        if isinstance(event, AuditEvent):
            parsed = event
        else:
            parsed = coerce_event(event, time_unit=self.config.time_unit)
        event_id = parsed.event_id
        if event_id is not None and not isinstance(event_id, tuple):
            # Scalar event IDs occupy a distinct hash-key namespace from the
            # tuple-based natural keys used when no explicit ID is present.
            key: Any = event_id
        else:
            key = parsed.dedupe_key()
        if key in self._seen:
            self.duplicate_events += 1
            bucket_index = parsed.timestamp_ms // self._bucket_ms
            self._duplicate_buckets[bucket_index] = (
                self._duplicate_buckets.get(bucket_index, 0) + 1
            )
            return False
        self._seen.add(key)
        self.total_events += 1

        position_state = self._positions.get(parsed.position)
        if position_state is None:
            position_state = _PositionState()
            self._positions[parsed.position] = position_state

        bucket_index = parsed.timestamp_ms // self._bucket_ms
        bucket = position_state.bucket(bucket_index)
        bucket[_BUCKET_OPPORTUNITIES] += 1

        if parsed.exposed:
            bucket[_BUCKET_EXPOSURES] += 1
            if parsed.label is None:
                bucket[_BUCKET_MISSING_LABELS] += 1
            else:
                bucket[_BUCKET_LABELED] += 1
                bucket[_BUCKET_LABEL_SUM] += parsed.label
        elif parsed.label is not None:
            # An item that was not displayed is never a negative feedback
            # observation, even if a malformed input carries click=0.
            bucket[_BUCKET_IGNORED_LABELS] += 1
            self.ignored_unexposed_labels += 1
        return True

    def update_many(self, events: Iterable[AuditEvent | Mapping[str, Any] | Any]) -> int:
        contributed = 0
        for event in events:
            if self.update(event):
                contributed += 1
        return contributed

    def state_summary(self) -> dict[str, int]:
        bucket_count = sum(len(state.buckets) for state in self._positions.values())
        return {
            "active_positions": len(self._positions),
            "time_buckets": bucket_count,
            "dedupe_keys": len(self._seen),
            "accepted_events": self.total_events,
            "duplicate_events": self.duplicate_events,
        }

    def report_window(
        self,
        start_ms: int,
        window_ms: int | None = None,
    ) -> WindowReport:
        window = self.config.window_ms if window_ms is None else window_ms
        if window is None:
            raise ValueError("window_ms is required when AuditConfig has no window_ms")
        if window <= 0:
            raise ValueError("window_ms must be positive")
        end_ms = start_ms + window
        return self.range_report(start_ms, end_ms)

    def report_at(self, end_ms: int, window_ms: int | None = None) -> WindowReport:
        window = self.config.window_ms if window_ms is None else window_ms
        if window is None:
            raise ValueError("window_ms is required when AuditConfig has no window_ms")
        return self.range_report(end_ms - window, end_ms)

    def range_report(self, start_ms: int, end_ms: int) -> WindowReport:
        if end_ms <= start_ms:
            raise ValueError("end_ms must be greater than start_ms")
        bucket_ms = self.config.effective_bucket_ms
        if start_ms % bucket_ms or end_ms % bucket_ms:
            raise ValueError(
                "window boundaries must align to the configured bucket grid; "
                "use a multiple of gcd(window_ms, slide_ms)"
            )

        aggregated: dict[int, list[float]] = {}
        for position, state in self._positions.items():
            totals = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            for bucket_index, counts in state.buckets.items():
                bucket_start = bucket_index * bucket_ms
                bucket_end = bucket_start + bucket_ms
                if bucket_start >= start_ms and bucket_end <= end_ms:
                    for index, value in enumerate(counts):
                        totals[index] += value
            if any(value != 0.0 for value in totals) or position in self._declared_positions:
                aggregated[position] = totals

        duplicate_count = 0
        for bucket_index, count in self._duplicate_buckets.items():
            bucket_start = bucket_index * bucket_ms
            if bucket_start >= start_ms and bucket_start + bucket_ms <= end_ms:
                duplicate_count += count

        return self._build_report(start_ms, end_ms, aggregated, duplicate_count)

    def snapshot(self) -> WindowReport:
        """Report all retained buckets as one open-ended aggregate."""
        aggregated: dict[int, list[float]] = {}
        for position, state in self._positions.items():
            totals = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            for counts in state.buckets.values():
                for index, value in enumerate(counts):
                    totals[index] += value
            aggregated[position] = totals
        return self._build_report(None, None, aggregated, self.duplicate_events)

    def _build_report(
        self,
        start_ms: int | None,
        end_ms: int | None,
        aggregated: dict[int, list[float]],
        duplicate_count: int,
    ) -> WindowReport:
        total_exposures_all = int(sum(values[_BUCKET_EXPOSURES] for values in aggregated.values()))
        reports: dict[int, PositionReport] = {}
        empty_positions: list[int] = []
        zero_weight_positions: list[int] = []
        missing_outcome_positions: list[int] = []
        invalid_positions: list[int] = []

        for position in sorted(aggregated):
            values = aggregated[position]
            report = _build_position_report(
                position=position,
                opportunities=int(values[_BUCKET_OPPORTUNITIES]),
                exposures=int(values[_BUCKET_EXPOSURES]),
                label_sum=float(values[_BUCKET_LABEL_SUM]),
                labeled=int(values[_BUCKET_LABELED]),
                missing=int(values[_BUCKET_MISSING_LABELS]),
                ignored_labels=int(values[_BUCKET_IGNORED_LABELS]),
                total_exposures=total_exposures_all,
                config=self.config,
            )
            reports[position] = report
            if report.status == Status.EMPTY_EXPOSURE.value:
                empty_positions.append(position)
            if report.status in {Status.ZERO_PROPENSITY.value, Status.ZERO_WEIGHT.value}:
                zero_weight_positions.append(position)
            if report.status == Status.MISSING_OUTCOME.value:
                missing_outcome_positions.append(position)
            if report.status == Status.INVALID_WEIGHT.value:
                invalid_positions.append(position)

        total_opportunities = sum(report.opportunities for report in reports.values())
        total_exposures = sum(report.exposures for report in reports.values())
        total_labeled = sum(report.labeled_exposures for report in reports.values())
        total_missing = sum(report.missing_labels for report in reports.values())
        total_label_sum = math.fsum(report.label_sum for report in reports.values())
        ignored_unexposed = int(sum(values[_BUCKET_IGNORED_LABELS] for values in aggregated.values()))

        raw_metric: float | None = None
        if total_exposures > 0 and total_missing == 0:
            raw_metric = total_label_sum / total_exposures

        computable = [
            report
            for report in reports.values()
            if report.status == Status.OK.value and report.weighted_positive_sum is not None
        ]
        weighted_positive = math.fsum(report.weighted_positive_sum for report in computable)
        weighted_exposure = math.fsum(report.weighted_exposure_sum or 0.0 for report in computable)
        computable_opportunities = sum(report.opportunities for report in computable)

        partial_ips = (
            weighted_positive / computable_opportunities
            if computable_opportunities > 0
            else None
        )
        partial_self = weighted_positive / weighted_exposure if weighted_exposure > 0 else None

        if not reports:
            status = Status.NO_DATA.value
            ips = None
            self_normalized = None
        elif invalid_positions:
            status = Status.INVALID_WEIGHT.value
            ips = None
            self_normalized = None
        elif zero_weight_positions:
            status = Status.ZERO_WEIGHT.value
            ips = None
            self_normalized = None
        elif missing_outcome_positions and self.config.require_complete_labels:
            status = Status.MISSING_OUTCOME.value
            ips = None
            self_normalized = None
        elif empty_positions:
            if total_exposures == 0:
                status = Status.EMPTY_EXPOSURE.value
            else:
                status = Status.PARTIAL_EMPTY_EXPOSURE.value
            ips = None
            self_normalized = None
        else:
            status = Status.OK.value
            ips = partial_ips
            self_normalized = partial_self

        label_coverage = total_labeled / total_exposures if total_exposures > 0 else None
        unique_events = total_opportunities

        return WindowReport(
            start_ms=start_ms,
            end_ms=end_ms,
            status=status,
            positions=reports,
            total_opportunities=total_opportunities,
            total_exposures=total_exposures,
            total_labeled_exposures=total_labeled,
            total_missing_labels=total_missing,
            total_label_sum=total_label_sum,
            raw_metric=raw_metric,
            ips_corrected_metric=ips,
            self_normalized_ips_metric=self_normalized,
            partial_corrected_metric=partial_ips,
            partial_self_normalized_metric=partial_self,
            label_coverage=label_coverage,
            unique_events=unique_events,
            duplicate_events=duplicate_count,
            ignored_unexposed_labels=ignored_unexposed,
            empty_positions=empty_positions,
            zero_weight_positions=zero_weight_positions,
        )
def _build_position_report(
    *,
    position: int,
    opportunities: int,
    exposures: int,
    label_sum: float,
    labeled: int,
    missing: int,
    ignored_labels: int,
    total_exposures: int,
    config: AuditConfig,
) -> PositionReport:
    observed_rate = exposures / opportunities if opportunities > 0 else None
    exposure_share = exposures / total_exposures if total_exposures > 0 else None
    raw_metric = label_sum / exposures if exposures > 0 and missing == 0 else None
    known_rate = label_sum / labeled if labeled > 0 else None

    status = Status.OK.value
    detail_parts: list[str] = []
    propensity: float | None = observed_rate
    weight: float | None = None
    weighted_positive: float | None = None
    weighted_exposure: float | None = None

    if config.weight_source == "estimated":
        if opportunities == 0:
            status = Status.NO_OPPORTUNITY.value
            propensity = None
            detail_parts.append("no request-position opportunity in window")
        elif exposures == 0:
            status = Status.EMPTY_EXPOSURE.value
            propensity = 0.0
            detail_parts.append("position has opportunities but no unique exposure")
        else:
            propensity = observed_rate
            weight = opportunities / exposures

    elif config.weight_source == "propensity":
        if position in config.propensities:
            propensity = float(config.propensities[position])
            if propensity == 0.0:
                status = Status.ZERO_PROPENSITY.value
                weight = None
                detail_parts.append("configured propensity is exactly zero")
            else:
                weight = 1.0 / propensity
        elif opportunities > 0 and exposures > 0:
            propensity = observed_rate
            weight = opportunities / exposures
            detail_parts.append("propensity missing; used empirical exposure rate")
        elif exposures == 0:
            status = Status.EMPTY_EXPOSURE.value
            propensity = 0.0
            detail_parts.append("no empirical exposure and no configured propensity")
        else:
            status = Status.NO_OPPORTUNITY.value
            propensity = None

    else:  # direct inverse-propensity correction weights
        propensity = observed_rate
        if position in config.weights:
            weight = float(config.weights[position])
            if weight == 0.0:
                status = Status.ZERO_WEIGHT.value
                detail_parts.append("configured correction weight is exactly zero")
            elif weight < 0.0 or not math.isfinite(weight):
                status = Status.INVALID_WEIGHT.value
                weight = None
                detail_parts.append("weight must be finite and non-negative")
        elif opportunities > 0 and exposures > 0:
            weight = opportunities / exposures
            detail_parts.append("weight missing; used empirical inverse exposure rate")
        elif exposures == 0:
            status = Status.EMPTY_EXPOSURE.value
            detail_parts.append("no exposure and no configured weight")
        else:
            status = Status.NO_OPPORTUNITY.value
            detail_parts.append("no opportunity and no configured weight")

    if status == Status.OK.value and missing > 0 and config.require_complete_labels:
        status = Status.MISSING_OUTCOME.value
        detail_parts.append(f"{missing} exposed event(s) have no outcome label")

    if weight is not None and status == Status.OK.value:
        weighted_positive = label_sum * weight
        weighted_exposure = exposures * weight
    elif weight == 0.0 and status == Status.ZERO_WEIGHT.value:
        weighted_positive = 0.0
        weighted_exposure = 0.0

    if ignored_labels:
        detail_parts.append(f"ignored-unexposed-labels={ignored_labels}")

    return PositionReport(
        position=position,
        status=status,
        opportunities=opportunities,
        exposures=exposures,
        labeled_exposures=labeled,
        missing_labels=missing,
        label_sum=label_sum,
        observed_exposure_rate=observed_rate,
        exposure_share=exposure_share,
        propensity=propensity,
        propensity_weight=weight,
        raw_metric=raw_metric,
        position_outcome_rate=known_rate,
        weighted_positive_sum=weighted_positive,
        weighted_exposure_sum=weighted_exposure,
        detail="; ".join(detail_parts),
    )


def sliding_window_starts(
    first_timestamp_ms: int,
    last_timestamp_ms: int,
    window_ms: int,
    slide_ms: int,
) -> list[int]:
    """Return deterministic event-time sliding window starts."""
    if window_ms <= 0 or slide_ms <= 0:
        raise ValueError("window_ms and slide_ms must be positive")
    first_start = (first_timestamp_ms // slide_ms) * slide_ms
    starts: list[int] = []
    start = first_start
    while start <= last_timestamp_ms and start + window_ms > first_timestamp_ms:
        starts.append(start)
        start += slide_ms
    return starts


def audit_events(
    events: Iterable[AuditEvent | Mapping[str, Any]],
    *,
    start_ms: int = 0,
    window_ms: int,
    config: AuditConfig | None = None,
) -> WindowReport:
    """Convenience one-window streaming-compatible evaluation."""
    if config is None:
        config = AuditConfig(window_ms=window_ms)
    auditor = ExposureAuditor(config)
    auditor.update_many(events)
    return auditor.report_window(start_ms, window_ms)
