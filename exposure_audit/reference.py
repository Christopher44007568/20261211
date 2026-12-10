from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal, getcontext
from typing import Any, Iterable, Mapping

from .model import AuditConfig, AuditEvent, Status, coerce_event
from .stream import sliding_window_starts


getcontext().prec = 60

ZERO = Decimal(0)
ONE = Decimal(1)


@dataclass(slots=True)
class ReferencePosition:
    position: int
    status: str
    opportunities: int
    exposures: int
    labeled_exposures: int
    missing_labels: int
    label_sum: Decimal
    observed_exposure_rate: Decimal | None
    exposure_share: Decimal | None
    propensity: Decimal | None
    propensity_weight: Decimal | None
    raw_metric: Decimal | None
    weighted_positive_sum: Decimal | None
    weighted_exposure_sum: Decimal | None


@dataclass(slots=True)
class ReferenceWindow:
    start_ms: int
    end_ms: int
    status: str
    positions: dict[int, ReferencePosition]
    total_opportunities: int
    total_exposures: int
    total_labeled_exposures: int
    total_missing_labels: int
    total_label_sum: Decimal
    raw_metric: Decimal | None
    ips_corrected_metric: Decimal | None
    self_normalized_ips_metric: Decimal | None
    duplicate_events: int
    ignored_unexposed_labels: int


def _decimal(value: float | int | Decimal | None) -> Decimal:
    if value is None:
        return ZERO
    if isinstance(value, Decimal):
        return value
    return Decimal(str(value))


def dedupe_events(events: Iterable[AuditEvent | Mapping[str, Any]], time_unit: str = "ms") -> tuple[list[AuditEvent], int]:
    unique: list[AuditEvent] = []
    seen: set[tuple[Any, ...]] = set()
    duplicates = 0
    for raw in events:
        event = coerce_event(raw, time_unit=time_unit)
        key = event.dedupe_key()
        if key in seen:
            duplicates += 1
            continue
        seen.add(key)
        unique.append(event)
    return unique, duplicates


def reference_window(
    events: Iterable[AuditEvent | Mapping[str, Any]],
    start_ms: int,
    end_ms: int,
    config: AuditConfig | None = None,
) -> ReferenceWindow:
    """Independent Decimal batch reference for one exact half-open window."""
    cfg = config or AuditConfig()
    normalized_events = [coerce_event(raw, time_unit=cfg.time_unit) for raw in events]
    all_events, _ = dedupe_events(normalized_events, time_unit=cfg.time_unit)
    window_events = [event for event in all_events if start_ms <= event.timestamp_ms < end_ms]

    seen_keys: set[tuple[Any, ...]] = set()
    duplicate_in_window = 0
    for event in normalized_events:
        key = event.dedupe_key()
        if key in seen_keys:
            if start_ms <= event.timestamp_ms < end_ms:
                duplicate_in_window += 1
        else:
            seen_keys.add(key)

    counts: dict[int, dict[str, int | Decimal]] = {}
    ignored_unexposed = 0
    for event in window_events:
        bucket = counts.setdefault(
            event.position,
            {
                "opportunities": 0,
                "exposures": 0,
                "labeled": 0,
                "missing": 0,
                "label_sum": ZERO,
            },
        )
        bucket["opportunities"] = int(bucket["opportunities"]) + 1
        if event.exposed:
            bucket["exposures"] = int(bucket["exposures"]) + 1
            if event.label is None:
                bucket["missing"] = int(bucket["missing"]) + 1
            else:
                bucket["labeled"] = int(bucket["labeled"]) + 1
                bucket["label_sum"] = _decimal(event.label) + _decimal(bucket["label_sum"])
        elif event.label is not None:
            ignored_unexposed += 1

    total_exposures_all = sum(int(item["exposures"]) for item in counts.values())
    positions: dict[int, ReferencePosition] = {}
    zero_positions: list[int] = []
    empty_positions: list[int] = []
    missing_positions: list[int] = []

    for position in sorted(counts):
        item = counts[position]
        opportunities = int(item["opportunities"])
        exposures = int(item["exposures"])
        labeled = int(item["labeled"])
        missing = int(item["missing"])
        label_sum = _decimal(item["label_sum"])

        observed_rate = Decimal(exposures) / Decimal(opportunities) if opportunities else None
        exposure_share = (
            Decimal(exposures) / Decimal(total_exposures_all) if total_exposures_all else None
        )
        raw_metric = label_sum / Decimal(exposures) if exposures and missing == 0 else None

        status = Status.OK.value
        propensity: Decimal | None = observed_rate
        weight: Decimal | None = None
        weighted_positive: Decimal | None = None
        weighted_exposure: Decimal | None = None

        if cfg.weight_source == "estimated":
            if opportunities == 0:
                status = Status.NO_OPPORTUNITY.value
                propensity = None
            elif exposures == 0:
                status = Status.EMPTY_EXPOSURE.value
                propensity = ZERO
                empty_positions.append(position)
            else:
                weight = Decimal(opportunities) / Decimal(exposures)

        elif cfg.weight_source == "propensity":
            if position in cfg.propensities:
                propensity = _decimal(cfg.propensities[position])
                if propensity == ZERO:
                    status = Status.ZERO_PROPENSITY.value
                    zero_positions.append(position)
                else:
                    weight = ONE / propensity
            elif opportunities and exposures:
                weight = Decimal(opportunities) / Decimal(exposures)
            elif exposures == 0:
                status = Status.EMPTY_EXPOSURE.value
                propensity = ZERO
                empty_positions.append(position)
            else:
                status = Status.NO_OPPORTUNITY.value
                propensity = None

        else:
            propensity = observed_rate
            if position in cfg.weights:
                weight = _decimal(cfg.weights[position])
                if weight == ZERO:
                    status = Status.ZERO_WEIGHT.value
                    zero_positions.append(position)
                elif weight < ZERO:
                    status = Status.INVALID_WEIGHT.value
                    weight = None
            elif opportunities and exposures:
                weight = Decimal(opportunities) / Decimal(exposures)
            elif exposures == 0:
                status = Status.EMPTY_EXPOSURE.value
                empty_positions.append(position)
            else:
                status = Status.NO_OPPORTUNITY.value

        if status == Status.OK.value and missing > 0 and cfg.require_complete_labels:
            status = Status.MISSING_OUTCOME.value
            missing_positions.append(position)

        if weight is not None and status == Status.OK.value:
            weighted_positive = label_sum * weight
            weighted_exposure = Decimal(exposures) * weight
        elif weight == ZERO and status == Status.ZERO_WEIGHT.value:
            weighted_positive = ZERO
            weighted_exposure = ZERO

        positions[position] = ReferencePosition(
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
            weighted_positive_sum=weighted_positive,
            weighted_exposure_sum=weighted_exposure,
        )

    total_opportunities = sum(position.opportunities for position in positions.values())
    total_exposures = sum(position.exposures for position in positions.values())
    total_labeled = sum(position.labeled_exposures for position in positions.values())
    total_missing = sum(position.missing_labels for position in positions.values())
    total_label_sum = sum((position.label_sum for position in positions.values()), ZERO)

    computable = [position for position in positions.values() if position.status == Status.OK.value]
    weighted_positive = sum(
        (position.weighted_positive_sum or ZERO for position in computable), ZERO
    )
    weighted_exposure = sum(
        (position.weighted_exposure_sum or ZERO for position in computable), ZERO
    )
    computable_opportunities = sum(position.opportunities for position in computable)

    if not positions:
        status = Status.NO_DATA.value
        ips = None
        self_normalized = None
    elif zero_positions:
        status = Status.ZERO_WEIGHT.value
        ips = None
        self_normalized = None
    elif missing_positions and cfg.require_complete_labels:
        status = Status.MISSING_OUTCOME.value
        ips = None
        self_normalized = None
    elif empty_positions:
        status = Status.EMPTY_EXPOSURE.value if total_exposures == 0 else Status.PARTIAL_EMPTY_EXPOSURE.value
        ips = None
        self_normalized = None
    else:
        status = Status.OK.value
        ips = (
            weighted_positive / Decimal(computable_opportunities)
            if computable_opportunities
            else None
        )
        self_normalized = weighted_positive / weighted_exposure if weighted_exposure else None

    return ReferenceWindow(
        start_ms=start_ms,
        end_ms=end_ms,
        status=status,
        positions=positions,
        total_opportunities=total_opportunities,
        total_exposures=total_exposures,
        total_labeled_exposures=total_labeled,
        total_missing_labels=total_missing,
        total_label_sum=total_label_sum,
        raw_metric=(
            total_label_sum / Decimal(total_exposures)
            if total_exposures and total_missing == 0
            else None
        ),
        ips_corrected_metric=ips,
        self_normalized_ips_metric=self_normalized,
        duplicate_events=duplicate_in_window,
        ignored_unexposed_labels=ignored_unexposed,
    )


def high_precision_windows(
    events: Iterable[AuditEvent | Mapping[str, Any]],
    *,
    window_ms: int,
    slide_ms: int,
    config: AuditConfig | None = None,
) -> list[ReferenceWindow]:
    cfg = config or AuditConfig(window_ms=window_ms, slide_ms=slide_ms)
    if cfg.window_ms != window_ms or cfg.slide_ms != slide_ms:
        cfg = AuditConfig(
            window_ms=window_ms,
            slide_ms=slide_ms,
            bucket_ms=cfg.bucket_ms,
            time_unit=cfg.time_unit,
            weight_source=cfg.weight_source,
            propensities=cfg.propensities,
            weights=cfg.weights,
            require_complete_labels=cfg.require_complete_labels,
        )
    unique, _ = dedupe_events(events, time_unit=cfg.time_unit)
    if not unique:
        return []
    starts = sliding_window_starts(
        min(event.timestamp_ms for event in unique),
        max(event.timestamp_ms for event in unique),
        window_ms,
        slide_ms,
    )
    return [
        reference_window(unique, start, start + window_ms, config=cfg)
        for start in starts
    ]
