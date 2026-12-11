"""Flexible parsing for streaming evidence records and shard fragments."""

from __future__ import annotations

import json
from typing import Any, Iterable

from .errors import InvalidRecordError
from .state import GROUP_A, GROUP_B, CountState, ShardSummary


_GROUP_ALIASES: dict[str, int] = {
    "0": GROUP_A,
    "a": GROUP_A,
    "arm_a": GROUP_A,
    "group_a": GROUP_A,
    "groupa": GROUP_A,
    "control": GROUP_A,
    "baseline": GROUP_A,
    "old": GROUP_A,
    "c": GROUP_A,
    "1": GROUP_B,
    "b": GROUP_B,
    "arm_b": GROUP_B,
    "group_b": GROUP_B,
    "groupb": GROUP_B,
    "treatment": GROUP_B,
    "experiment": GROUP_B,
    "variant": GROUP_B,
    "new": GROUP_B,
    "t": GROUP_B,
}

_SUCCESS_WORDS = {
    "1", "true", "yes", "y", "success", "s", "hit", "click", "clicked",
    "converted", "conversion", "positive", "pos", "winner",
}
_FAILURE_WORDS = {
    "0", "false", "no", "n", "failure", "f", "miss", "missed",
    "negative", "neg", "nonconversion", "no_click", "loss",
}

_GROUP_KEYS = (
    "group", "group_id", "group_name", "arm", "variant", "bucket",
    "cohort", "channel", "side", "treatment_group",
)
_OUTCOME_KEYS = (
    "outcome", "y", "label", "response", "result", "value", "event",
    "success", "is_success", "successful", "converted", "conversion",
    "clicked", "click", "positive", "hit",
)
_SUCCESS_COUNT_KEYS = (
    "successes", "success_count", "success_counts", "successful_count",
    "true_count", "positives", "positive_count", "conversions",
    "conversion_count", "clicks", "click_count", "hits",
)
_FAILURE_COUNT_KEYS = (
    "failures", "failure_count", "failure_counts", "failed_count",
    "false_count", "negatives", "negative_count", "non_conversions",
    "nonconversions", "misses", "miss_count", "no_clicks",
)
_MISSING_KEYS = ("missing", "is_missing", "observed", "present", "has_data")


def normalize_group(group: Any) -> int:
    """Normalize supported group identifiers to canonical indices 0 and 1."""

    if isinstance(group, bool):
        raise InvalidRecordError("group must not be a boolean")
    if isinstance(group, int):
        if group in (GROUP_A, GROUP_B):
            return group
        # Common spreadsheet/API numbering uses 1 and 2 for the two arms.
        if group == 1:
            return GROUP_A
        if group == 2:
            return GROUP_B
        raise InvalidRecordError(f"unsupported group index: {group!r}")
    if isinstance(group, str):
        key = group.strip().lower().replace("-", "_").replace(" ", "_")
        if key in _GROUP_ALIASES:
            return _GROUP_ALIASES[key]
        if key.isdigit():
            return normalize_group(int(key))
    raise InvalidRecordError(f"unsupported group identifier: {group!r}")


def normalize_outcome(outcome: Any) -> int:
    """Normalize a binary outcome to ``0`` or ``1``."""

    if isinstance(outcome, bool):
        return int(outcome)
    if isinstance(outcome, int):
        if outcome in (0, 1):
            return outcome
        raise InvalidRecordError(f"binary outcome must be 0 or 1, got {outcome!r}")
    if isinstance(outcome, float):
        if outcome.is_integer() and int(outcome) in (0, 1):
            return int(outcome)
        raise InvalidRecordError(f"binary outcome must be 0 or 1, got {outcome!r}")
    if isinstance(outcome, str):
        key = outcome.strip().lower()
        if key in _SUCCESS_WORDS:
            return 1
        if key in _FAILURE_WORDS:
            return 0
    raise InvalidRecordError(f"unsupported binary outcome: {outcome!r}")


def _first_present(record: dict[str, Any], keys: tuple[str, ...]) -> tuple[str, Any] | None:
    for key in keys:
        if key in record and record[key] is not None:
            return key, record[key]
    return None


def _is_missing_record(record: dict[str, Any]) -> bool:
    for key in ("missing", "is_missing"):
        if record.get(key) is True:
            return True
    for key in ("observed", "present", "has_data"):
        if key in record and record[key] is False:
            return True
    status = record.get("status")
    return isinstance(status, str) and status.strip().lower() in {"missing", "absent", "unobserved"}


def apply_record(state: CountState, record: Any) -> int:
    """Apply one supported record to ``state`` and return observed count.

    Missing records increment ``missing`` and do not alter the four counts.
    Aggregate count records contribute their total number of binary trials.
    """

    if record is None:
        state.add_missing()
        return 0

    if isinstance(record, ShardSummary):
        state.add_state(record.to_state())
        return record.evidence_updates

    if isinstance(record, CountState):
        state.add_state(record)
        return record.updates

    if isinstance(record, str):
        text = record.strip()
        if not text:
            state.add_missing()
            return 0
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise InvalidRecordError(
                "string records must be JSON objects, or use update(group, outcome)"
            ) from exc
        return apply_record(state, parsed)

    if isinstance(record, (tuple, list)):
        if len(record) != 2:
            raise InvalidRecordError("tuple records must be (group, outcome)")
        group = normalize_group(record[0])
        outcome = normalize_outcome(record[1])
        state.add_binary(group, outcome)
        return 1

    if not isinstance(record, dict):
        raise InvalidRecordError(f"unsupported evidence record type: {type(record).__name__}")

    if _is_missing_record(record):
        state.add_missing()
        return 0

    group_field = _first_present(record, _GROUP_KEYS)
    if group_field is None:
        # A record carrying only explicit missing-group information is missing.
        if any(key in record for key in _MISSING_KEYS):
            state.add_missing()
            return 0
        raise InvalidRecordError("record is missing a group identifier")
    group = normalize_group(group_field[1])

    success_field = _first_present(record, _SUCCESS_COUNT_KEYS)
    failure_field = _first_present(record, _FAILURE_COUNT_KEYS)
    if success_field is not None or failure_field is not None:
        successes = success_field[1] if success_field is not None else 0
        failures = failure_field[1] if failure_field is not None else 0
        return state.add_counts(group, successes, failures)

    outcome_field = _first_present(record, _OUTCOME_KEYS)
    if outcome_field is None:
        raise InvalidRecordError("record has neither an outcome nor success/failure counts")
    outcome = normalize_outcome(outcome_field[1])
    state.add_binary(group, outcome)
    return 1


def apply_many(state: CountState, records: Iterable[Any]) -> int:
    """Apply an iterable of records and return the number of observed units."""

    applied = 0
    for record in records:
        applied += apply_record(state, record)
    return applied
