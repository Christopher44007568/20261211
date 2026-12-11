"""Low-overhead path for the canonical mapping benchmark schema."""

from __future__ import annotations

from typing import Any

from .model import EvaluatorConfig, IssueCounts, PairState


CANONICAL_KEYS = frozenset(("vote_id", "left_model", "right_model", "outcome"))


def _blank(value: Any) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def ingest_canonical_mapping(
    record: dict[str, Any],
    accumulator: Any,
    diagnostics: IssueCounts,
    seen: set[Any],
    config: EvaluatorConfig,
) -> bool:
    """Ingest one canonical record.

    Returns ``True`` when the record was handled by the fast path. Returns
    ``False`` for schemas or value forms that need the general parser.
    """
    if type(record) is not dict or not CANONICAL_KEYS.issubset(record.keys()):
        return False
    if not config.deduplicate_votes or config.duplicate_policy != "vote_id":
        return False

    vote_value = record["vote_id"]
    if vote_value is not None and (isinstance(vote_value, bool) or not isinstance(vote_value, (str, int))):
        return False

    left = record["left_model"]
    right = record["right_model"]
    if _blank(left) and _blank(right):
        diagnostics.add_issue("missing_both_sides")
        return True
    if _blank(left) or _blank(right):
        diagnostics.add_issue("missing_one_side")
        return True
    if isinstance(left, str):
        left = left.strip()
    if isinstance(right, str):
        right = right.strip()
    if left == right:
        diagnostics.add_issue("same_model")
        return True
    if isinstance(left, (str, int)) and isinstance(right, (str, int)) and type(left) is type(right):
        pass
    elif isinstance(left, str) or isinstance(right, str):
        # Mixed numeric/string identities are normalized by the general parser.
        return False
    else:
        return False

    outcome = record["outcome"]
    if outcome == "tie" or outcome == "TIE":
        canonical_outcome = "tie"
    elif outcome == left or outcome == right:
        canonical_outcome = "decisive"
    else:
        return False

    if vote_value is not None:
        if vote_value in seen:
            diagnostics.duplicate_votes += 1
            return True
        seen.add(vote_value)

    if left < right:
        low_id, high_id = left, right
        low_is_left = True
    else:
        low_id, high_id = right, left
        low_is_left = False

    pair_key = (low_id, high_id)
    state = accumulator.pairs.get(pair_key)
    if state is None:
        state = PairState(low_id=low_id, high_id=high_id)
        accumulator.pairs[pair_key] = state

    if canonical_outcome == "tie":
        if low_is_left:
            state.low_left_ties += 1
        else:
            state.high_left_ties += 1
    elif outcome == low_id:
        if low_is_left:
            state.low_left_low_wins += 1
        else:
            state.high_left_low_wins += 1
    elif low_is_left:
        state.low_left_high_wins += 1
    else:
        state.high_left_high_wins += 1

    accumulator.valid_ballots += 1
    diagnostics.valid_ballots += 1
    if canonical_outcome == "tie":
        diagnostics.tie_ballots += 1
    else:
        diagnostics.decisive_ballots += 1
    return True


def ingest_canonical_tuple(
    record: tuple[Any, ...],
    accumulator: Any,
    diagnostics: IssueCounts,
    seen: set[Any],
    config: EvaluatorConfig,
) -> bool:
    """Fast path for ``(vote_id, left_model, right_model, outcome)`` tuples."""
    if len(record) < 4 or not config.deduplicate_votes or config.duplicate_policy != "vote_id":
        return False

    vote_value, left, right, outcome = record[:4]
    if vote_value is not None and (isinstance(vote_value, bool) or not isinstance(vote_value, (str, int))):
        return False

    if _blank(left) and _blank(right):
        diagnostics.add_issue("missing_both_sides")
        return True
    if _blank(left) or _blank(right):
        diagnostics.add_issue("missing_one_side")
        return True
    if isinstance(left, str):
        left = left.strip()
    if isinstance(right, str):
        right = right.strip()
    if left == right:
        diagnostics.add_issue("same_model")
        return True
    if not (isinstance(left, (str, int)) and isinstance(right, (str, int)) and type(left) is type(right)):
        return False

    if outcome == "tie" or outcome == "TIE":
        canonical_outcome = "tie"
    elif outcome == left or outcome == right:
        canonical_outcome = "decisive"
    else:
        return False

    if vote_value is not None:
        if vote_value in seen:
            diagnostics.duplicate_votes += 1
            return True
        seen.add(vote_value)

    if left < right:
        low_id, high_id = left, right
        low_is_left = True
    else:
        low_id, high_id = right, left
        low_is_left = False

    pair_key = (low_id, high_id)
    state = accumulator.pairs.get(pair_key)
    if state is None:
        state = PairState(low_id=low_id, high_id=high_id)
        accumulator.pairs[pair_key] = state

    if canonical_outcome == "tie":
        if low_is_left:
            state.low_left_ties += 1
        else:
            state.high_left_ties += 1
    elif outcome == low_id:
        if low_is_left:
            state.low_left_low_wins += 1
        else:
            state.high_left_low_wins += 1
    elif low_is_left:
        state.low_left_high_wins += 1
    else:
        state.high_left_high_wins += 1

    accumulator.valid_ballots += 1
    diagnostics.valid_ballots += 1
    if canonical_outcome == "tie":
        diagnostics.tie_ballots += 1
    else:
        diagnostics.decisive_ballots += 1
    return True
