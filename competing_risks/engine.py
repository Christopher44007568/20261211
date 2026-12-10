"""Aalen-Johansen cumulative-incidence engine and report construction."""

from __future__ import annotations
import math
from typing import Any, Iterable

from .accumulator import CompetingRiskAccumulator
from .errors import DataValidationError
from .model import CIFReport, Curve, CurvePoint, STATUS_OK
from .sorting import time_sort_key, type_sort_key


def compute_cif(
    records: Iterable[Any],
    *,
    accumulator: CompetingRiskAccumulator | None = None,
    **accumulator_kwargs: Any,
) -> CIFReport:
    """Convenience one-shot entry point for an iterable of records."""
    acc = accumulator or CompetingRiskAccumulator(**accumulator_kwargs)
    acc.update(records)
    return build_report(acc)


def build_report(acc: CompetingRiskAccumulator) -> CIFReport:
    """Compute cause-specific CIFs, all-cause risk, ties, and conservation."""
    event_counts = acc._event_counts
    censor_counts = acc._censor_counts

    all_times = sorted(set(event_counts) | set(censor_counts), key=time_sort_key)
    event_times = [time for time in all_times if event_counts.get(time)]
    event_types = sorted(
        {cause for groups in event_counts.values() for cause in groups},
        key=type_sort_key,
    )

    event_total = sum(count for groups in event_counts.values() for count in groups.values())
    censor_total = sum(censor_counts.values())
    n_subjects = event_total + censor_total

    if n_subjects == 0 or not event_times:
        return _empty_report(acc, n_subjects, event_total, censor_total, event_types, all_times)

    at_risk = n_subjects
    survival = 1.0
    cif = {cause: 0.0 for cause in event_types}

    aligned_at_risk: list[int] = []
    aligned_event_total: list[int] = []
    aligned_censor_total: list[int] = []
    aligned_survival_before: list[float] = []
    survival_after: list[float] = []
    overall_risk: list[float] = []
    stacked_risk: list[float] = []

    cause_values: dict[Any, list[float]] = {cause: [] for cause in event_types}
    cause_increments: dict[Any, list[float]] = {cause: [] for cause in event_types}
    cause_event_counts: dict[Any, list[int]] = {cause: [] for cause in event_types}

    tie_groups: list[dict[str, Any]] = []
    pair_tie_counts: dict[tuple[Any, Any], dict[str, Any]] = {}

    max_abs_difference = 0.0
    max_naive_excess = 0.0

    for time in all_times:
        groups = event_counts.get(time) or {}
        censored_here = int(censor_counts.get(time, 0))
        counts_by_cause = {cause: int(groups.get(cause, 0)) for cause in event_types}
        events_here = sum(counts_by_cause.values())

        if events_here == 0:
            # Censoring at a time without events removes subjects from the
            # risk set but does not change any cumulative incidence.
            at_risk -= censored_here
            if at_risk < 0:
                raise DataValidationError("censoring counts exceed the declared subject total")
            continue

        if at_risk <= 0:
            raise DataValidationError(f"risk set is empty before event time {time!r}")
        if at_risk < events_here + censored_here:
            raise DataValidationError(f"risk set at time {time!r} is smaller than its terminal records")

        survival_before = survival
        increments: dict[Any, float] = {}
        for cause in event_types:
            cause_events = counts_by_cause[cause]
            increment = survival_before * (cause_events / at_risk) if cause_events else 0.0
            increments[cause] = increment
            if increment:
                cif[cause] = math.fsum((cif[cause], increment))

        # Standard all-cause Aalen-Johansen/Kaplan-Meier update. Censoring at
        # this timestamp remains in Y for the event calculation because the
        # convention is events first, censoring after the event step.
        survival = survival_before * (1.0 - events_here / at_risk)
        standard_overall = 1.0 - survival
        stacked_fsum = math.fsum(cif.values())
        stacked_naive = sum(cif[cause] for cause in event_types)

        # Float addition can place a separately accumulated cause sum one ULP
        # above the product-form all-cause estimate. Emit the conservative
        # canonical total so the stacking invariant holds for ordinary sums.
        overall = max(standard_overall, stacked_naive)
        max_abs_difference = max(max_abs_difference, abs(stacked_fsum - overall))
        max_naive_excess = max(max_naive_excess, max(0.0, stacked_naive - overall))

        aligned_at_risk.append(at_risk)
        aligned_event_total.append(events_here)
        aligned_censor_total.append(censored_here)
        aligned_survival_before.append(survival_before)
        survival_after.append(survival)
        overall_risk.append(overall)
        stacked_risk.append(stacked_fsum)

        active_causes = [cause for cause in event_types if counts_by_cause[cause] > 0]
        for cause in event_types:
            cause_values[cause].append(cif[cause])
            cause_increments[cause].append(increments[cause])
            cause_event_counts[cause].append(counts_by_cause[cause])

        if events_here > 1 or len(active_causes) > 1:
            tie_groups.append(
                {
                    "time": time,
                    "total_events": events_here,
                    "censor_count": censored_here,
                    "active_cause_count": len(active_causes),
                    "cause_counts": {cause: counts_by_cause[cause] for cause in active_causes},
                    "multi_event": events_here > 1,
                    "concurrent_cause_pairs": len(active_causes) * (len(active_causes) - 1) // 2,
                }
            )

        for left_index, left in enumerate(active_causes):
            for right in active_causes[left_index + 1 :]:
                key = (left, right)
                entry = pair_tie_counts.get(key)
                if entry is None:
                    entry = {
                        "type_a": left,
                        "type_b": right,
                        "shared_time_points": 0,
                        "events_at_shared_times_a": 0,
                        "events_at_shared_times_b": 0,
                        "concurrent_subject_pairs": 0,
                    }
                    pair_tie_counts[key] = entry
                entry["shared_time_points"] += 1
                entry["events_at_shared_times_a"] += counts_by_cause[left]
                entry["events_at_shared_times_b"] += counts_by_cause[right]
                entry["concurrent_subject_pairs"] += (
                    counts_by_cause[left] * counts_by_cause[right]
                )

        at_risk -= events_here + censored_here
        if at_risk < 0:
            raise DataValidationError(f"risk set became negative after time {time!r}")

    curves = _build_curves(
        event_types=event_types,
        times=event_times,
        cause_values=cause_values,
        cause_increments=cause_increments,
        cause_event_counts=cause_event_counts,
        aligned_at_risk=aligned_at_risk,
        survival_before=aligned_survival_before,
    )

    overlap_pairs = [pair_tie_counts[key] for key in sorted(pair_tie_counts, key=type_sort_key)]
    conservation_tolerance = 1e-12
    conservation = {
        "max_abs_difference_between_type_sum_and_overall": max_abs_difference,
        "max_naive_sum_excess_over_overall": max_naive_excess,
        "tolerance": conservation_tolerance,
        "sum_is_within_tolerance": bool(max_abs_difference <= conservation_tolerance),
        "naive_sum_does_not_exceed_with_tolerance": bool(
            max_naive_excess <= conservation_tolerance
        ),
        "final_type_sum": math.fsum(cif.values()),
        "final_overall_risk": overall_risk[-1] if overall_risk else 0.0,
    }

    return CIFReport(
        n_subjects=n_subjects,
        event_count=event_total,
        censor_count=censor_total,
        event_types=event_types,
        times=event_times,
        all_times=all_times,
        at_risk=aligned_at_risk,
        event_counts_total=aligned_event_total,
        censor_counts=aligned_censor_total,
        survival_after=survival_after,
        overall_risk=overall_risk,
        stacked_risk=stacked_risk,
        cause_values=cause_values,
        cause_increments=cause_increments,
        cause_event_counts=cause_event_counts,
        curves=curves,
        tie_groups=tie_groups,
        overlap_pairs=overlap_pairs,
        conservation=conservation,
        convention={
            "estimator": "Aalen-Johansen",
            "tie_order": "events_before_censoring_at_same_time",
            "risk_set_at_event_time": "includes_records_censored_at_same_time",
            "competing_events_are_not_censored": True,
            "zero_type_policy": acc.zero_type_policy,
            "empty_type_policy": acc.empty_type_policy,
        },
        censor_labels=acc._censor_values,
    )


def _build_curves(
    *,
    event_types: list[Any],
    times: list[Any],
    cause_values: dict[Any, list[float]],
    cause_increments: dict[Any, list[float]],
    cause_event_counts: dict[Any, list[int]],
    aligned_at_risk: list[int],
    survival_before: list[float],
) -> dict[Any, Curve]:
    curves: dict[Any, Curve] = {}
    for cause in event_types:
        change_indices = [
            index
            for index, count in enumerate(cause_event_counts[cause])
            if count > 0
        ]
        change_times = [times[index] for index in change_indices]
        change_values = [cause_values[cause][index] for index in change_indices]
        change_increments = [cause_increments[cause][index] for index in change_indices]
        change_counts = [cause_event_counts[cause][index] for index in change_indices]
        change_at_risk = [aligned_at_risk[index] for index in change_indices]
        change_survival_before = [survival_before[index] for index in change_indices]
        points = [
            CurvePoint(
                time=change_times[index],
                value=change_values[index],
                increment=change_increments[index],
                event_count=change_counts[index],
                at_risk=change_at_risk[index],
                survival_before=change_survival_before[index],
            )
            for index in range(len(change_indices))
        ]
        curves[cause] = Curve(
            cause=cause,
            status=STATUS_OK,
            times=change_times,
            values=change_values,
            increments=change_increments,
            event_counts=change_counts,
            at_risk=change_at_risk,
            survival_before=change_survival_before,
            points=points,
            total_events=sum(change_counts),
            _keys=[time_sort_key(time) for time in change_times],
        )
    return curves


def _empty_report(
    acc: CompetingRiskAccumulator,
    n_subjects: int,
    event_total: int,
    censor_total: int,
    event_types: list[Any],
    all_times: list[Any],
) -> CIFReport:
    return CIFReport(
        n_subjects=n_subjects,
        event_count=event_total,
        censor_count=censor_total,
        event_types=event_types,
        times=[],
        all_times=all_times,
        at_risk=[],
        event_counts_total=[],
        censor_counts=[],
        survival_after=[],
        overall_risk=[],
        stacked_risk=[],
        cause_values={cause: [] for cause in event_types},
        cause_increments={cause: [] for cause in event_types},
        cause_event_counts={cause: [] for cause in event_types},
        curves={},
        tie_groups=[],
        overlap_pairs=[],
        conservation={
            "max_abs_difference_between_type_sum_and_overall": 0.0,
            "max_naive_sum_excess_over_overall": 0.0,
            "tolerance": 1e-12,
            "sum_is_within_tolerance": True,
            "naive_sum_does_not_exceed_with_tolerance": True,
            "final_type_sum": 0.0,
            "final_overall_risk": 0.0,
        },
        convention={
            "estimator": "Aalen-Johansen",
            "tie_order": "events_before_censoring_at_same_time",
            "risk_set_at_event_time": "includes_records_censored_at_same_time",
            "competing_events_are_not_censored": True,
            "zero_type_policy": acc.zero_type_policy,
            "empty_type_policy": acc.empty_type_policy,
        },
        censor_labels=acc._censor_values,
    )
