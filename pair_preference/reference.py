"""Independent high-precision whole-batch reference.

This reference keeps plain integer pair counters and evaluates every rate and
interval with 60-digit Decimal arithmetic. It does not use the streaming
``PairPreferenceAccumulator`` or report builder, so randomized acceptance can
detect aggregation or merge errors.
"""

from __future__ import annotations

from collections import defaultdict
from decimal import Decimal
from typing import Any, Iterable

from .model import EvaluatorConfig, IssueCounts, RecordIssue
from .normalize import content_dedupe_key, parse_record
from .statistics import confidence_dict


def _decimal_rate(numerator: int, denominator: int) -> float | None:
    if denominator <= 0:
        return None
    return float(Decimal(numerator) / Decimal(denominator))


def _tie_adjusted_rate(wins: int, ties: int, total: int) -> float | None:
    if total <= 0:
        return None
    return float((Decimal(2 * wins) + Decimal(ties)) / Decimal(2 * total))


def _empty_pair() -> dict[str, int]:
    return {
        "low_left_low_wins": 0,
        "low_left_high_wins": 0,
        "low_left_ties": 0,
        "high_left_low_wins": 0,
        "high_left_high_wins": 0,
        "high_left_ties": 0,
    }


def exact_batch_reference(
    records: Iterable[Any],
    config: EvaluatorConfig | None = None,
) -> dict[str, Any]:
    """Compute the expected whole-batch result using direct dictionary folds."""
    config = config or EvaluatorConfig()
    pair_counts: dict[tuple[str, str], dict[str, int]] = {}
    diagnostics = IssueCounts()
    seen_votes: set[str] = set()

    for record in records:
        diagnostics.records_seen += 1
        parsed = parse_record(record, config)
        if parsed.issue is not None or parsed.ballot is None:
            diagnostics.add_issue(parsed.issue or RecordIssue.UNPARSEABLE)
            continue

        ballot = parsed.ballot
        key = parsed.vote_key
        if key is None and config.duplicate_policy == "content":
            key = content_dedupe_key(ballot)
        if config.deduplicate_votes and key is not None:
            if key in seen_votes:
                diagnostics.duplicate_votes += 1
                continue
            seen_votes.add(key)

        counts = pair_counts.setdefault(ballot.pair_key, _empty_pair())
        if ballot.canonical_outcome == "tie":
            field = "low_left_ties" if ballot.low_is_presented_left else "high_left_ties"
        elif ballot.canonical_outcome == "canonical_low_wins":
            field = "low_left_low_wins" if ballot.low_is_presented_left else "high_left_low_wins"
        else:
            field = "low_left_high_wins" if ballot.low_is_presented_left else "high_left_high_wins"
        counts[field] += 1

        diagnostics.valid_ballots += 1
        if ballot.canonical_outcome == "tie":
            diagnostics.tie_ballots += 1
        else:
            diagnostics.decisive_ballots += 1

    pair_reports: list[dict[str, Any]] = []
    model_totals: dict[str, dict[str, int]] = defaultdict(
        lambda: {"wins": 0, "losses": 0, "ties": 0, "comparisons": 0}
    )

    for low_id, high_id in sorted(pair_counts):
        counts = pair_counts[(low_id, high_id)]
        low_wins = counts["low_left_low_wins"] + counts["high_left_low_wins"]
        high_wins = counts["low_left_high_wins"] + counts["high_left_high_wins"]
        ties = counts["low_left_ties"] + counts["high_left_ties"]
        total = low_wins + high_wins + ties
        decisive = low_wins + high_wins

        pair_reports.append(
            {
                "model_low": low_id,
                "model_high": high_id,
                "low_wins": low_wins,
                "high_wins": high_wins,
                "ties": ties,
                "total": total,
                "decisive_total": decisive,
                "low_win_rate": _decimal_rate(low_wins, total),
                "high_win_rate": _decimal_rate(high_wins, total),
                "tie_rate": _decimal_rate(ties, total),
                "low_decisive_win_rate": _decimal_rate(low_wins, decisive),
                "high_decisive_win_rate": _decimal_rate(high_wins, decisive),
                "low_tie_adjusted_win_rate": _tie_adjusted_rate(low_wins, ties, total),
                "high_tie_adjusted_win_rate": _tie_adjusted_rate(high_wins, ties, total),
                "low_win_rate_ci": confidence_dict(low_wins, total, config.confidence),
                "high_win_rate_ci": confidence_dict(high_wins, total, config.confidence),
                "low_decisive_win_rate_ci": confidence_dict(low_wins, decisive, config.confidence),
                "high_decisive_win_rate_ci": confidence_dict(high_wins, decisive, config.confidence),
                "orientation_counts": counts,
            }
        )

        for model_id, wins, losses in (
            (low_id, low_wins, high_wins),
            (high_id, high_wins, low_wins),
        ):
            totals = model_totals[model_id]
            totals["wins"] += wins
            totals["losses"] += losses
            totals["ties"] += ties
            totals["comparisons"] += total

    ranking = _reference_ranking(model_totals, config)
    return {
        "schema": "decimal-batch-reference-v1",
        "config": config.to_dict(),
        "diagnostics": diagnostics.to_dict(),
        "pairs": pair_reports,
        "ranking": ranking,
        "model_totals": dict(model_totals),
    }


def _reference_ranking(
    model_totals: dict[str, dict[str, int]],
    config: EvaluatorConfig,
) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for model_id, totals in model_totals.items():
        comparisons = totals["comparisons"]
        decisive = totals["wins"] + totals["losses"]
        strict = Decimal(totals["wins"]) / Decimal(comparisons) if comparisons else None
        decisive_rate = Decimal(totals["wins"]) / Decimal(decisive) if decisive else None
        adjusted = (Decimal(2 * totals["wins"]) + Decimal(totals["ties"])) / Decimal(2 * comparisons) if comparisons else None
        entries.append(
            {
                "model_id": model_id,
                "wins": totals["wins"],
                "losses": totals["losses"],
                "ties": totals["ties"],
                "comparisons": comparisons,
                "strict_win_rate": float(strict) if strict is not None else None,
                "decisive_win_rate": float(decisive_rate) if decisive_rate is not None else None,
                "tie_adjusted_score": float(adjusted) if adjusted is not None else None,
            }
        )

    def key(entry: dict[str, Any]) -> tuple[float, float, float, int, int, str]:
        strict = entry["strict_win_rate"] if entry["strict_win_rate"] is not None else -1.0
        decisive = entry["decisive_win_rate"] if entry["decisive_win_rate"] is not None else -1.0
        adjusted = entry["tie_adjusted_score"] if entry["tie_adjusted_score"] is not None else -1.0
        if config.ranking_basis == "strict_win":
            primary = strict
        elif config.ranking_basis == "decisive_win":
            primary = decisive
        else:
            primary = adjusted
        return -primary, -decisive, -strict, -entry["wins"], -entry["comparisons"], entry["model_id"]

    entries.sort(key=key)
    for rank, entry in enumerate(entries, 1):
        entry["rank"] = rank
    return entries
