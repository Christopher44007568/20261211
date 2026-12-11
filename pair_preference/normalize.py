"""Input normalization and canonical pairwise identity.

The parser accepts mapping records and the documented compact tuple form.
Model IDs are case-sensitive strings. Only presentation slot labels are mapped
to canonical low/high identities; swapping slots never changes the pair key or
the canonical winner identity.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from .model import Ballot, EvaluatorConfig, Outcome, ParsedRecord, RecordIssue


VOTE_ID_KEYS = (
    "vote_id",
    "comparison_id",
    "comparison_uuid",
    "vote_uuid",
    "ballot_id",
    "ballot_uuid",
    "vote_key",
    "poll_id",
    "id",
)

LEFT_SIDE_KEYS = (
    "left_model",
    "model_left",
    "presented_left",
    "left_id",
    "left",
    "model_a",
    "modelA",
    "model_1",
    "model1",
    "first_model",
    "prompt_a",
    "response_a",
    "candidate_a",
    "a",
)

RIGHT_SIDE_KEYS = (
    "right_model",
    "model_right",
    "presented_right",
    "right_id",
    "right",
    "model_b",
    "modelB",
    "model_2",
    "model2",
    "second_model",
    "prompt_b",
    "response_b",
    "candidate_b",
    "b",
)

OUTCOME_KEYS = (
    "outcome",
    "result",
    "choice",
    "selected",
    "selection",
    "winner",
    "winning_model",
    "vote",
    "decision",
    "preferred",
    "preference",
    "label",
)

TIE_TOKENS = {
    "tie",
    "tied",
    "draw",
    "drawn",
    "equal",
    "equality",
    "same",
    "dead_heat",
    "deadheat",
    "平局",
    "平",
    "平手",
    "不分胜负",
}

LEFT_TOKENS = {
    "left",
    "l",
    "a",
    "model_a",
    "modela",
    "first",
    "first_model",
    "left_model",
    "0",
    "0.0",
}

RIGHT_TOKENS = {
    "right",
    "r",
    "b",
    "model_b",
    "modelb",
    "second",
    "second_model",
    "right_model",
    "1",
    "1.0",
}


def model_identity(value: Any) -> str | None:
    """Return the stable string identity of a model reference."""
    if value is None:
        return None
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        text = value.strip()
        return text or None
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        if value.is_integer():
            return str(int(value))
        return repr(value)
    if isinstance(value, Mapping):
        for key in ("model_id", "id", "name", "model", "key", "slug"):
            if key in value and value[key] is not None:
                identity = model_identity(value[key])
                if identity is not None:
                    return identity
        return None
    if hasattr(value, "model_id"):
        return model_identity(getattr(value, "model_id"))
    if hasattr(value, "id") and not isinstance(value, str):
        return model_identity(getattr(value, "id"))


def _first_mapping_value(record: Mapping[str, Any], keys: Sequence[str]) -> Any:
    for key in keys:
        if key in record and record[key] is not None:
            return record[key]
    return None


def _extract_sides(record: Mapping[str, Any]) -> tuple[str | None, str | None]:
    left_value = _first_mapping_value(record, LEFT_SIDE_KEYS)
    right_value = _first_mapping_value(record, RIGHT_SIDE_KEYS)

    pair_value = record.get("models") or record.get("model_ids") or record.get("pair")
    if pair_value is not None and (left_value is None or right_value is None):
        if isinstance(pair_value, Mapping):
            if left_value is None:
                left_value = pair_value.get("model_a") or pair_value.get("left") or pair_value.get("first")
            if right_value is None:
                right_value = pair_value.get("model_b") or pair_value.get("right") or pair_value.get("second")
        elif isinstance(pair_value, Sequence) and not isinstance(pair_value, (str, bytes)) and len(pair_value) >= 2:
            if left_value is None:
                left_value = pair_value[0]
            if right_value is None:
                right_value = pair_value[1]

    return model_identity(left_value), model_identity(right_value)


def _boolean_outcome(record: Mapping[str, Any]) -> str | None:
    tie_value = _first_mapping_value(record, ("is_tie", "tie", "is_draw", "draw", "tied"))
    if tie_value is True or (isinstance(tie_value, str) and tie_value.strip().lower() in TIE_TOKENS):
        return Outcome.TIE

    left_value = _first_mapping_value(
        record,
        ("left_wins", "left_win", "a_wins", "a_win", "model_a_wins", "winner_is_left", "first_wins"),
    )
    if left_value is True or (isinstance(left_value, str) and left_value.strip().lower() in {"true", "1", "yes"}):
        return Outcome.LEFT

    right_value = _first_mapping_value(
        record,
        ("right_wins", "right_win", "b_wins", "b_win", "model_b_wins", "winner_is_right", "second_wins"),
    )
    if right_value is True or (isinstance(right_value, str) and right_value.strip().lower() in {"true", "1", "yes"}):
        return Outcome.RIGHT

    return None


def _normalize_token(value: Any) -> str:
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip().lower()


def _resolve_outcome(
    value: Any,
    left_id: str | None,
    right_id: str | None,
) -> str | None:
    if value is None:
        return None

    if isinstance(value, str):
        token = value.strip()
        if token == left_id:
            return Outcome.LEFT
        if token == right_id:
            return Outcome.RIGHT
        normalized = token.lower()
        if normalized in TIE_TOKENS:
            return Outcome.TIE
        if normalized in LEFT_TOKENS:
            return Outcome.LEFT
        if normalized in RIGHT_TOKENS:
            return Outcome.RIGHT
        return None

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        winner_id = model_identity(value)
        if winner_id == left_id:
            return Outcome.LEFT
        if winner_id == right_id:
            return Outcome.RIGHT
        if float(value) == 0.0:
            return Outcome.LEFT
        if float(value) == 1.0:
            return Outcome.RIGHT
        return None

    if isinstance(value, Mapping):
        for key in ("outcome", "choice", "selected", "winner", "result", "label", "decision"):
            if key in value:
                resolved = _resolve_outcome(value[key], left_id, right_id)
                if resolved is not None:
                    return resolved
        winner_id = model_identity(value)
        if winner_id == left_id:
            return Outcome.LEFT
        if winner_id == right_id:
            return Outcome.RIGHT
        return None

    winner_id = model_identity(value)
    if winner_id is not None and winner_id == left_id:
        return Outcome.LEFT
    if winner_id is not None and winner_id == right_id:
        return Outcome.RIGHT

    token = _normalize_token(value)
    if token in TIE_TOKENS:
        return Outcome.TIE
    if token in LEFT_TOKENS:
        return Outcome.LEFT
    if token in RIGHT_TOKENS:
        return Outcome.RIGHT
    return None


def _vote_key(record: Mapping[str, Any]) -> str | None:
    value = _first_mapping_value(record, VOTE_ID_KEYS)
    if value is None:
        return None
    if isinstance(value, Mapping):
        value = value.get("id") or value.get("vote_id") or value.get("key")
    identity = model_identity(value)
    return f"vote:{identity}" if identity is not None else None


def _parse_mapping(record: Mapping[str, Any], config: EvaluatorConfig) -> ParsedRecord:
    vote_key = _vote_key(record)
    left_id, right_id = _extract_sides(record)

    if left_id is None and right_id is None:
        return ParsedRecord(issue=RecordIssue.MISSING_BOTH_SIDES, vote_key=vote_key)
    if left_id is None or right_id is None:
        return ParsedRecord(issue=RecordIssue.MISSING_ONE_SIDE, vote_key=vote_key)
    if left_id == right_id:
        return ParsedRecord(issue=RecordIssue.SAME_MODEL, vote_key=vote_key)

    outcome_value = _first_mapping_value(record, OUTCOME_KEYS)
    if outcome_value is not None:
        outcome = _resolve_outcome(outcome_value, left_id, right_id)
        if outcome is not None:
            return _make_ballot(vote_key, left_id, right_id, outcome)

    outcome = _boolean_outcome(record)
    if outcome is not None:
        return _make_ballot(vote_key, left_id, right_id, outcome)

    if outcome_value is None:
        return ParsedRecord(issue=RecordIssue.MISSING_OUTCOME, vote_key=vote_key)
    return ParsedRecord(issue=RecordIssue.INVALID_OUTCOME, vote_key=vote_key)


def _parse_sequence(record: Sequence[Any], config: EvaluatorConfig) -> ParsedRecord:
    if len(record) == 3:
        left_value, right_value, outcome_value = record
        vote_key = None
    elif len(record) >= 4:
        # Compact documented schema:
        # (vote_id, left_model, right_model, outcome[, shard_id, position])
        vote_value, left_value, right_value, outcome_value = record[:4]
        vote_key = f"vote:{model_identity(vote_value)}" if model_identity(vote_value) is not None else None
    else:
        return ParsedRecord(issue=RecordIssue.UNPARSEABLE)

    left_id = model_identity(left_value)
    right_id = model_identity(right_value)
    if left_id is None and right_id is None:
        return ParsedRecord(issue=RecordIssue.MISSING_BOTH_SIDES, vote_key=vote_key)
    if left_id is None or right_id is None:
        return ParsedRecord(issue=RecordIssue.MISSING_ONE_SIDE, vote_key=vote_key)
    if left_id == right_id:
        return ParsedRecord(issue=RecordIssue.SAME_MODEL, vote_key=vote_key)

    outcome = _resolve_outcome(outcome_value, left_id, right_id)
    if outcome is None:
        return ParsedRecord(issue=RecordIssue.INVALID_OUTCOME, vote_key=vote_key)
    return _make_ballot(vote_key, left_id, right_id, outcome)


def _make_ballot(
    vote_key: str | None,
    left_id: str,
    right_id: str,
    outcome: str,
) -> ParsedRecord:
    if left_id < right_id:
        low_id, high_id = left_id, right_id
        low_is_left = True
    else:
        low_id, high_id = right_id, left_id
        low_is_left = False

    if outcome == Outcome.TIE:
        canonical_outcome = Outcome.TIE
    elif outcome == Outcome.LEFT:
        canonical_outcome = Outcome.CANONICAL_LOW if left_id == low_id else Outcome.CANONICAL_HIGH
    else:
        canonical_outcome = Outcome.CANONICAL_LOW if right_id == low_id else Outcome.CANONICAL_HIGH

    ballot = Ballot(
        vote_key=vote_key,
        pair_key=(low_id, high_id),
        low_id=low_id,
        high_id=high_id,
        canonical_outcome=canonical_outcome,
        low_is_presented_left=low_is_left,
    )
    return ParsedRecord(ballot=ballot, vote_key=vote_key)


def parse_record(record: Any, config: EvaluatorConfig | None = None) -> ParsedRecord:
    """Parse one record without aggregating or deduplicating."""
    config = config or EvaluatorConfig()
    if isinstance(record, Mapping):
        return _parse_mapping(record, config)
    if isinstance(record, Sequence) and not isinstance(record, (str, bytes, bytearray)):
        return _parse_sequence(record, config)
    if hasattr(record, "to_dict") and callable(record.to_dict):
        return _parse_mapping(record.to_dict(), config)
    return ParsedRecord(issue=RecordIssue.UNPARSEABLE)


def content_dedupe_key(ballot: Ballot) -> str:
    return f"content:{ballot.signature()}"
