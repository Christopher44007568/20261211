"""State normalization and optional label alignment."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from .errors import InvalidStateError


MISSING = object()

DEFAULT_MISSING_TOKENS = frozenset(
    {
        "",
        "none",
        "null",
        "nan",
        "na",
        "n/a",
        "missing",
        "<missing>",
        "unknown",
        "unknown_state",
        "?",
        "？",
        "缺失",
        "缺省",
        "空",
        "未知",
    }
)

MISSING_POLICIES = frozenset({"break", "error", "explicit"})


def is_missing_value(value: Any, extra_tokens: frozenset[Any] | set[Any] | None = None) -> bool:
    """Return whether a raw state value denotes a missing observation.

    Only structural nulls and explicit missing tokens are recognized. A numeric
    code such as ``-1`` is not silently treated as missing unless the caller
    adds it through ``missing_values``.
    """

    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    if isinstance(value, str):
        if value in DEFAULT_MISSING_TOKENS:
            return True
        # Normal labels are usually not missing tokens. Only perform the
        # allocation-heavy normalization for short, token-like strings.
        if len(value) <= 16:
            text = value.strip().lower()
            if text in DEFAULT_MISSING_TOKENS:
                return True
    if extra_tokens is not None:
        try:
            if value in extra_tokens:
                return True
        except TypeError:
            # Unhashable values such as dictionaries are not scalar states.
            return False
    return False


def validate_label(label: Any) -> Any:
    """Ensure a state label is hashable and therefore usable as an identity."""

    try:
        hash(label)
    except TypeError as exc:
        raise InvalidStateError(f"state labels must be hashable, got {type(label).__name__}") from exc
    return label


def apply_label_mapping(label: Any, mapping: Mapping[Any, Any] | None) -> Any:
    """Apply a shard-local or global state map.

    A mapping is an alias map from the raw label in one shard to the canonical
    label used by the complete sequence. Labels absent from the map remain
    unchanged, which supports partial renaming maps.
    """

    if mapping is None:
        return label
    try:
        return mapping[label]
    except KeyError:
        return label
    except TypeError as exc:
        raise InvalidStateError("state mapping keys and values must be hashable") from exc


def sort_labels(labels: list[Any]) -> list[Any]:
    """Return a deterministic label order independent of shard arrival order."""

    def sort_key(label: Any) -> tuple[str, str]:
        return (type(label).__name__, repr(label))

    return sorted(labels, key=sort_key)
