"""Deterministic ordering for numeric, temporal, and mixed keys."""

from __future__ import annotations

import math
from datetime import date, datetime, timezone
from decimal import Decimal
from typing import Any


def time_sort_key(value: Any) -> tuple[Any, ...]:
    """Return a comparable sort key for observation times.

    Numeric times are ordered numerically. ISO-like strings are parsed when
    possible. Other strings use lexicographic order, and unsupported objects
    use their representation so sorting remains deterministic.
    """
    if isinstance(value, bool):
        return (0, int(value), "")
    if isinstance(value, (int, float, Decimal)):
        if isinstance(value, float) and not math.isfinite(value):
            return (4, 0.0, repr(value))
        return (0, float(value), "")
    if isinstance(value, datetime):
        if value.tzinfo is not None:
            value = value.astimezone(timezone.utc).replace(tzinfo=None)
        return (1, float(value.timestamp()), "")
    if isinstance(value, date):
        return (1, float(datetime(value.year, value.month, value.day).timestamp()), "")
    if isinstance(value, str):
        text = value.strip()
        try:
            return (0, float(text), "")
        except ValueError:
            pass
        try:
            parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
            if parsed.tzinfo is not None:
                parsed = parsed.astimezone(timezone.utc).replace(tzinfo=None)
            return (1, float(parsed.timestamp()), "")
        except ValueError:
            return (2, 0.0, text)
    return (3, 0.0, repr(value))


def type_sort_key(value: Any) -> tuple[Any, ...]:
    """Return a stable order for event labels of potentially mixed types."""
    if value is None:
        return (3, 0, "")
    if isinstance(value, bool):
        return (0, int(value), "")
    if isinstance(value, (int, float, Decimal)):
        return (0, float(value), "")
    if isinstance(value, str):
        return (1, 0, value)
    return (2, 0, repr(value))
