"""O(active model pair) aggregation and report construction."""

from __future__ import annotations

import json
from collections import defaultdict
from typing import Any

from .model import (
    EvaluationReport,
    EvaluatorConfig,
    IssueCounts,
    PairState,
    PairStatus,
    ReportStatus,
)
from .statistics import confidence_dict


class PairPreferenceAccumulator:
    """Accumulate canonical pair counters.

    The only retained aggregation state is ``pairs``. Each value has a fixed
    number of integer counters, so memory grows with the number of active
    unordered model pairs rather than with votes, shards, or replay history.
    """

    def __init__(self) -> None:
        self.pairs: dict[tuple[str, str], PairState] = {}
        self.valid_ballots = 0

    def add_ballot(self, ballot: Any) -> None:
        state = self.pairs.get(ballot.pair_key)
        if state is None:
            state = PairState(low_id=ballot.low_id, high_id=ballot.high_id)
            self.pairs[ballot.pair_key] = state
        state.add_ballot(ballot)
        self.valid_ballots += 1

    def merge(self, other: "PairPreferenceAccumulator") -> None:
        for pair_key, state in other.pairs.items():
            target = self.pairs.get(pair_key)
            if target is None:
                copied = PairState(low_id=state.low_id, high_id=state.high_id)
                copied.merge(state)
                self.pairs[pair_key] = copied
            else:
                target.merge(state)
        self.valid_ballots += other.valid_ballots

    @property
    def active_pair_count(self) -> int:
        return len(self.pairs)

    def state_summary(self) -> dict[str, int]:
        return {
            "active_model_pairs": len(self.pairs),
            "pair_state_blocks": len(self.pairs),
            "fixed_counters_per_pair": 6,
            "valid_ballots_held_in_counters": self.valid_ballots,
        }


def _ratio(numerator: int, denominator: int) -> float | None:
    if denominator <= 0:
        return None
    return numerator / denominator


def _pair_id(low_id: str, high_id: str) -> str:
    return json.dumps([low_id, high_id], ensure_ascii=False, separators=(",", ":"))


def _orientation_block(
    low_wins: int,
    high_wins: int,
    ties: int,
) -> dict[str, int]:
    return {
        "canonical_low_wins": low_wins,
        "canonical_high_wins": high_wins,
        "ties": ties,
        "total": low_wins + high_wins + ties,
        "decisive_total": low_wins + high_wins,
    }


def _direction_metrics(
    model_id: str,
    wins: int,
    losses: int,
    ties: int,
    total: int,
    confidence: float,
) -> dict[str, Any]:
    decisive = wins + losses
    return {
        "model_id": model_id,
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "comparisons": total,
        "win_rate": _ratio(wins, total),
        "tie_rate": _ratio(ties, total),
        "decisive_win_rate": _ratio(wins, decisive),
        "tie_adjusted_win_rate": (wins + 0.5 * ties) / total if total else None,
        "win_rate_ci95": confidence_dict(wins, total, confidence),
        "decisive_win_rate_ci95": confidence_dict(wins, decisive, confidence),
    }


def _pair_position_metrics(state: PairState) -> dict[str, Any]:
    a_dec = state.low_left_low_wins + state.low_left_high_wins
    b_dec = state.high_left_low_wins + state.high_left_high_wins
    a_total = a_dec + state.low_left_ties
    b_total = b_dec + state.high_left_ties

    if a_dec > 0 and b_dec > 0:
        balanced_low_decisive = 0.5 * (
            state.low_left_low_wins / a_dec
            + state.high_left_low_wins / b_dec
        )
    else:
        balanced_low_decisive = _ratio(state.low_wins, state.decisive_total)

    if a_total > 0 and b_total > 0:
        balanced_low_tie_adjusted = 0.5 * (
            (state.low_left_low_wins + 0.5 * state.low_left_ties) / a_total
            + (state.high_left_low_wins + 0.5 * state.high_left_ties) / b_total
        )
    else:
        balanced_low_tie_adjusted = (
            (state.low_wins + 0.5 * state.ties) / state.total if state.total else None
        )

    left_selected = state.low_left_low_wins + state.high_left_high_wins
    right_selected = state.low_left_high_wins + state.high_left_low_wins
    decisive_positions = left_selected + right_selected
    left_selection_rate = _ratio(left_selected, decisive_positions)

    return {
        "left_selected_decisive": left_selected,
        "right_selected_decisive": right_selected,
        "left_selection_rate": left_selection_rate,
        "position_bias": (left_selection_rate - 0.5) if left_selection_rate is not None else None,
        "both_presentation_orders_observed": a_dec > 0 and b_dec > 0,
        "orientation_balanced_low_decisive_win_rate": balanced_low_decisive,
        "orientation_balanced_low_tie_adjusted_score": balanced_low_tie_adjusted,
        "orientation_balanced_high_tie_adjusted_score": (
            1.0 - balanced_low_tie_adjusted
            if balanced_low_tie_adjusted is not None
            else None
        ),
    }


def _build_pair_reports(
    accumulator: PairPreferenceAccumulator,
    config: EvaluatorConfig,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, int]], dict[str, float | int | None]]:
    pair_reports: list[dict[str, Any]] = []
    model_totals: dict[str, dict[str, int]] = defaultdict(
        lambda: {"wins": 0, "losses": 0, "ties": 0, "comparisons": 0}
    )

    global_left = 0
    global_right = 0
    pairs_both_orders = 0
    pairs_single_order = 0

    for pair_key in sorted(accumulator.pairs):
        state = accumulator.pairs[pair_key]
        if state.ties == 0 and state.decisive_total > 0:
            status = PairStatus.DECISIVE
        elif state.decisive_total == 0 and state.ties > 0:
            status = PairStatus.TIE_ONLY
        else:
            status = PairStatus.MIXED

        position = _pair_position_metrics(state)
        if position["both_presentation_orders_observed"]:
            pairs_both_orders += 1
        else:
            pairs_single_order += 1
        global_left += position["left_selected_decisive"]  # type: ignore[arg-type]
        global_right += position["right_selected_decisive"]  # type: ignore[arg-type]

        low_metrics = _direction_metrics(
            state.low_id,
            state.low_wins,
            state.high_wins,
            state.ties,
            state.total,
            config.confidence,
        )
        high_metrics = _direction_metrics(
            state.high_id,
            state.high_wins,
            state.low_wins,
            state.ties,
            state.total,
            config.confidence,
        )

        pair_report = {
            "pair_id": _pair_id(state.low_id, state.high_id),
            "model_low": state.low_id,
            "model_high": state.high_id,
            "status": status,
            "low_wins": state.low_wins,
            "high_wins": state.high_wins,
            "ties": state.ties,
            "total": state.total,
            "decisive_total": state.decisive_total,
            "low_win_rate": low_metrics["win_rate"],
            "high_win_rate": high_metrics["win_rate"],
            "tie_rate": _ratio(state.ties, state.total),
            "low_decisive_win_rate": low_metrics["decisive_win_rate"],
            "high_decisive_win_rate": high_metrics["decisive_win_rate"],
            "low_tie_adjusted_win_rate": low_metrics["tie_adjusted_win_rate"],
            "high_tie_adjusted_win_rate": high_metrics["tie_adjusted_win_rate"],
            "low_win_rate_ci": low_metrics["win_rate_ci95"],
            "high_win_rate_ci": high_metrics["win_rate_ci95"],
            "low_decisive_win_rate_ci": low_metrics["decisive_win_rate_ci95"],
            "high_decisive_win_rate_ci": high_metrics["decisive_win_rate_ci95"],
            "presentation_orientations": {
                "canonical_low_presented_left": _orientation_block(
                    state.low_left_low_wins,
                    state.low_left_high_wins,
                    state.low_left_ties,
                ),
                "canonical_high_presented_left": _orientation_block(
                    state.high_left_low_wins,
                    state.high_left_high_wins,
                    state.high_left_ties,
                ),
            },
            "position_bias": position,
            "models": {
                state.low_id: low_metrics,
                state.high_id: high_metrics,
            },
        }
        pair_reports.append(pair_report)

        for model_id, wins, losses in (
            (state.low_id, state.low_wins, state.high_wins),
            (state.high_id, state.high_wins, state.low_wins),
        ):
            totals = model_totals[model_id]
            totals["wins"] += wins
            totals["losses"] += losses
            totals["ties"] += state.ties
            totals["comparisons"] += state.total

    decisive_positions = global_left + global_right
    position_report = {
        "left_selected_decisive": global_left,
        "right_selected_decisive": global_right,
        "left_selection_rate": _ratio(global_left, decisive_positions),
        "position_bias_minus_half": (
            global_left / decisive_positions - 0.5 if decisive_positions else None
        ),
        "pairs_with_both_presentation_orders": pairs_both_orders,
        "pairs_with_single_presentation_order": pairs_single_order,
        "interpretation": (
            "Canonical pair metrics are invariant to slot exchange. The slot-level "
            "selection rate is a diagnostic because exchanging physical positions "
            "also exchanges the left and right labels."
        ),
    }
    return pair_reports, dict(model_totals), position_report


def _build_ranking(
    model_totals: dict[str, dict[str, int]],
    balanced_sum: dict[str, float],
    balanced_weight: dict[str, int],
    config: EvaluatorConfig,
) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for model_id, totals in model_totals.items():
        comparisons = totals["comparisons"]
        decisive = totals["wins"] + totals["losses"]
        strict_rate = _ratio(totals["wins"], comparisons)
        decisive_rate = _ratio(totals["wins"], decisive)
        tie_adjusted = (totals["wins"] + 0.5 * totals["ties"]) / comparisons if comparisons else None
        balanced_score = (
            balanced_sum[model_id] / balanced_weight[model_id]
            if balanced_weight.get(model_id, 0) > 0
            else None
        )
        ci = confidence_dict(totals["wins"], comparisons, config.confidence)
        entries.append(
            {
                "model_id": model_id,
                "wins": totals["wins"],
                "losses": totals["losses"],
                "ties": totals["ties"],
                "comparisons": comparisons,
                "strict_win_rate": strict_rate,
                "decisive_win_rate": decisive_rate,
                "tie_adjusted_score": tie_adjusted,
                "position_balanced_score": balanced_score,
                "win_rate_ci": ci,
            }
        )

    def sort_key(entry: dict[str, Any]) -> tuple[float, float, float, int, int, str]:
        strict = entry["strict_win_rate"] if entry["strict_win_rate"] is not None else -1.0
        decisive = entry["decisive_win_rate"] if entry["decisive_win_rate"] is not None else -1.0
        adjusted = entry["tie_adjusted_score"] if entry["tie_adjusted_score"] is not None else -1.0
        balanced = entry["position_balanced_score"] if entry["position_balanced_score"] is not None else -1.0
        if config.ranking_basis == "strict_win":
            primary = strict
        elif config.ranking_basis == "decisive_win":
            primary = decisive
        elif config.ranking_basis == "position_balanced":
            primary = balanced
        else:
            primary = adjusted
        return (
            -primary,
            -decisive,
            -strict,
            -entry["wins"],
            -entry["comparisons"],
            entry["model_id"],
        )

    entries.sort(key=sort_key)
    ranking: list[dict[str, Any]] = []
    for rank, entry in enumerate(entries, start=1):
        score_key = {
            "strict_win": "strict_win_rate",
            "decisive_win": "decisive_win_rate",
            "position_balanced": "position_balanced_score",
            "tie_adjusted": "tie_adjusted_score",
        }[config.ranking_basis]
        ranking.append(
            {
                "rank": rank,
                "ranking_basis": config.ranking_basis,
                "score": entry[score_key],
                **entry,
            }
        )
    return ranking


def _top_level_status(diagnostics: IssueCounts) -> tuple[str, list[str]]:
    flags: list[str] = []
    if diagnostics.records_seen == 0:
        return ReportStatus.EMPTY, ["empty_input"]

    if diagnostics.tie_ballots > 0:
        flags.append("tie_samples_present")
    if diagnostics.duplicate_votes > 0:
        flags.append("duplicate_votes_detected")
    if diagnostics.missing_one_side > 0:
        flags.append("missing_one_side_records")
    if diagnostics.missing_both_sides > 0:
        flags.append("missing_both_sides_records")
    if diagnostics.same_model > 0:
        flags.append("same_model_records")
    if diagnostics.missing_outcome > 0:
        flags.append("missing_outcome_records")
    if diagnostics.invalid_outcome > 0:
        flags.append("invalid_outcome_records")
    if diagnostics.unparseable > 0:
        flags.append("unparseable_records")

    if diagnostics.valid_ballots == 0:
        if diagnostics.missing_one_side == diagnostics.records_seen:
            status = ReportStatus.ALL_MISSING_ONE_SIDE
            flags.append("all_records_have_exactly_one_missing_side")
        elif diagnostics.missing_both_sides == diagnostics.records_seen:
            status = ReportStatus.ALL_MISSING_BOTH_SIDES
            flags.append("all_records_have_both_sides_missing")
        else:
            status = ReportStatus.ALL_INVALID
            flags.append("no_valid_comparison")
        return status, flags

    if diagnostics.decisive_ballots == 0 and diagnostics.tie_ballots > 0:
        status = ReportStatus.ALL_TIES
        flags.append("all_valid_ballots_are_ties")
    else:
        status = ReportStatus.OK
    return status, flags


def build_report(
    accumulator: PairPreferenceAccumulator,
    diagnostics: IssueCounts,
    config: EvaluatorConfig,
    shard_reports: list[dict[str, Any]] | None = None,
) -> EvaluationReport:
    pair_reports, model_totals, position_report = _build_pair_reports(accumulator, config)
    balanced_sum: dict[str, float] = {}
    balanced_weight: dict[str, int] = {}
    # Recover balanced aggregates from pair reports to keep one calculation path.
    for pair in pair_reports:
        position = pair["position_bias"]
        low = pair["model_low"]
        high = pair["model_high"]
        balanced_low = position["orientation_balanced_low_tie_adjusted_score"]
        if balanced_low is not None:
            balanced_sum[low] = balanced_sum.get(low, 0.0) + pair["total"] * balanced_low
            balanced_weight[low] = balanced_weight.get(low, 0) + pair["total"]
            balanced_high = position["orientation_balanced_high_tie_adjusted_score"] or 0.0
            balanced_sum[high] = balanced_sum.get(high, 0.0) + pair["total"] * balanced_high
            balanced_weight[high] = balanced_weight.get(high, 0) + pair["total"]

    ranking = _build_ranking(model_totals, balanced_sum, balanced_weight, config)
    status, flags = _top_level_status(diagnostics)

    summary = diagnostics.to_dict()
    summary.update(accumulator.state_summary())
    summary["active_models"] = len(model_totals)

    return EvaluationReport(
        status=status,
        flags=flags,
        config=config.to_dict(),
        diagnostics=summary,
        pairs=pair_reports,
        ranking=ranking,
        position_bias=position_report,
        shard_reports=shard_reports or [],
    )
