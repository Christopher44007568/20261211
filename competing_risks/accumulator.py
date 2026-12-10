"""Sparse streaming accumulator for competing-risk event records."""

from __future__ import annotations
import sys
from dataclasses import dataclass
from itertools import chain
from typing import Any, Iterable, Mapping

from .errors import DataValidationError, EmptyEventTypeError


DEFAULT_CENSOR_LABELS = frozenset(
    {
        0,
        "0",
        None,
        "",
        "censor",
        "censored",
        "censoring",
        "lost",
        "lost_to_followup",
        "withdrawn",
        "withdrawal",
    }
)

DEFAULT_CENSOR_WORDS = frozenset(
    {
        "censor",
        "censored",
        "censoring",
        "lost",
        "lost_to_followup",
        "withdrawn",
        "withdrawal",
    }
)

TIME_FIELD_ALIASES = (
    "time",
    "t",
    "timestamp",
    "event_time",
    "observed_time",
    "observation_time",
    "duration",
    "date",
    "时间",
    "时点",
    "发生时间",
)

TYPE_FIELD_ALIASES = (
    "event_type",
    "cause_type",
    "event_cause",
    "cause",
    "failure_type",
    "type",
    "kind",
    "category",
    "event_code",
    "event",
    "事件类型",
    "类型",
    "原因",
)

EVENT_FLAG_FIELD_ALIASES = (
    "event_observed",
    "observed",
    "is_event",
    "event_indicator",
    "event_flag",
    "failure_indicator",
    "has_event",
    "是否事件",
    "事件标志",
)

CENSOR_FLAG_FIELD_ALIASES = (
    "censored",
    "is_censored",
    "censor",
    "is_censor",
    "censoring",
    "是否删失",
    "删失",
)

STATUS_FIELD_ALIASES = ("event_status", "status", "state", "outcome", "状态")

_TRUE_WORDS = {"1", "true", "yes", "y", "event", "failure", "failed", "发生", "是"}
_FALSE_WORDS = {
    "0",
    "false",
    "no",
    "n",
    "censor",
    "censored",
    "censoring",
    "lost",
    "withdrawn",
    "删失",
    "未发生",
}


@dataclass(frozen=True)
class DictFields:
    time: str
    type: str | None = None
    event_flag: str | None = None
    censor_flag: str | None = None
    status: str | None = None


def parse_boolean_flag(value: Any) -> bool | None:
    """Parse common boolean, numeric, and textual event/censor flags."""
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        text = value.strip().lower()
        if text in _TRUE_WORDS:
            return True
        if text in _FALSE_WORDS:
            return False
    return bool(value)


def _normalized_key(key: Any) -> str:
    return str(key).strip().lower().replace(" ", "_")


class CompetingRiskAccumulator:
    """Accumulate sparse counts keyed by ``(time, event_type)``.

    The hot path stores only aggregate counts. It does not retain the input
    records, so memory grows with the number of active time/type cells rather
    than with the number of delivered rows.
    """

    def __init__(
        self,
        *,
        censor_labels: Iterable[Any] = DEFAULT_CENSOR_LABELS,
        censor_words: Iterable[str] = DEFAULT_CENSOR_WORDS,
        zero_type_policy: str = "censor",
        empty_type_policy: str = "censor",
        time_field: str | None = None,
        type_field: str | None = None,
        event_field: str | None = None,
        censor_field: str | None = None,
        status_field: str | None = None,
    ) -> None:
        if zero_type_policy not in {"censor", "cause"}:
            raise ValueError("zero_type_policy must be 'censor' or 'cause'")
        if empty_type_policy not in {"censor", "ignore", "error"}:
            raise ValueError("empty_type_policy must be 'censor', 'ignore', or 'error'")

        labels = set(censor_labels)
        if zero_type_policy == "cause":
            labels.discard(0)
            labels.discard("0")
            labels.discard(False)
        if empty_type_policy == "ignore":
            labels.discard(None)
            labels.discard("")

        self._censor_values = frozenset(labels)
        self._censor_words = frozenset(str(word).strip().lower() for word in censor_words)
        self.zero_type_policy = zero_type_policy
        self.empty_type_policy = empty_type_policy

        self._event_counts: dict[Any, dict[Any, int]] = {}
        self._censor_counts: dict[Any, int] = {}
        self._record_count = 0

        self._field_overrides = DictFields(
            time=time_field or "",
            type=type_field,
            event_flag=event_field,
            censor_flag=censor_field,
            status=status_field,
        )

    # ------------------------------------------------------------------ input

    def update(self, records: Iterable[Any] | "CompetingRiskAccumulator") -> "CompetingRiskAccumulator":
        """Feed one batch of records or merge another accumulator."""
        if isinstance(records, CompetingRiskAccumulator):
            return self.merge(records)

        iterator = iter(records)
        try:
            first = next(iterator)
        except StopIteration:
            return self

        if isinstance(first, Mapping):
            self._feed_dicts(chain((first,), iterator))
        elif isinstance(first, (tuple, list)):
            self._feed_rows(chain((first,), iterator))
        else:
            raise DataValidationError(
                "records must be tuples/lists of (time, type[, observed]) or mappings"
            )
        return self

    def update_chunks(self, chunks: Iterable[Iterable[Any]]) -> "CompetingRiskAccumulator":
        """Feed many chunks without making chunk boundaries affect the result."""
        for chunk in chunks:
            self.update(chunk)
        return self

    def add(
        self,
        time: Any,
        cause: Any,
        count: int = 1,
        *,
        observed: bool | int | str | None = None,
        censored: bool | int | str | None = None,
    ) -> "CompetingRiskAccumulator":
        """Add one individual record or a nonnegative integer count."""
        count_index = self._validate_count(count)
        if time is None:
            raise DataValidationError("event time must not be None")

        is_censor = self._explicit_censor(observed=observed, censored=censored)
        if is_censor is None:
            classification = self._classify_label(cause)
            if classification == "ignore":
                self._record_count += 1
                return self
            is_censor = classification == "censor"

        self._store(time, cause, count_index, is_censor)
        self._record_count += 1
        return self

    def add_event(self, time: Any, cause: Any, count: int = 1) -> "CompetingRiskAccumulator":
        """Add a record explicitly marked as a competing event."""
        return self.add(time, cause, count, observed=True)

    def add_censor(self, time: Any, count: int = 1, code: Any = 0) -> "CompetingRiskAccumulator":
        """Add a record explicitly marked as censoring."""
        return self.add(time, code, count, censored=True)

    # ------------------------------------------------------------- hot paths

    def _feed_rows(self, rows: Iterable[tuple[Any, ...] | list[Any]]) -> None:
        events = self._event_counts
        censors = self._censor_counts
        record_count = 0
        dict_schema_cache: dict[tuple[str, ...], DictFields] = {}

        for row in rows:
            record_count += 1
            if isinstance(row, Mapping):
                dict_fields = self._dict_fields_for_row(row, dict_schema_cache)
                self._consume_dict_row(row, dict_fields, record_count)
                continue
            try:
                time = row[0]
                kind = row[1]
            except (IndexError, KeyError, TypeError) as exc:
                raise DataValidationError(f"row {record_count} must contain time and type") from exc

            explicit = parse_boolean_flag(row[2]) if len(row) > 2 else None
            if explicit is True:
                is_censor = False
            elif explicit is False:
                is_censor = True
            else:
                classification = self._classify_label(kind)
                if classification == "ignore":
                    continue
                is_censor = classification == "censor"

            if is_censor:
                censors[time] = censors.get(time, 0) + 1
            else:
                group = events.get(time)
                if group is None:
                    group = {}
                    events[time] = group
                group[kind] = group.get(kind, 0) + 1

        self._record_count += record_count

    def _feed_dicts(self, rows: Iterable[Mapping[str, Any]]) -> None:
        record_count = 0
        schema_cache: dict[tuple[str, ...], DictFields] = {}

        for row in rows:
            record_count += 1
            fields = self._dict_fields_for_row(row, schema_cache)
            self._consume_dict_row(row, fields, record_count)

        self._record_count += record_count

    def _dict_fields_for_row(
        self, row: Mapping[str, Any], cache: dict[tuple[str, ...], DictFields]
    ) -> DictFields:
        signature = tuple(sorted(str(key) for key in row.keys()))
        cached = cache.get(signature)
        if cached is not None:
            return cached
        fields = self._resolve_dict_fields(row)
        cache[signature] = fields
        return fields

    def _consume_dict_row(
        self, row: Mapping[str, Any], fields: DictFields, record_count: int
    ) -> None:
        time = row.get(fields.time)
        if time is None:
            raise DataValidationError(f"dict row {record_count} is missing time field {fields.time!r}")
        kind = row.get(fields.type) if fields.type is not None else None

        explicit_censor: bool | None = None
        if fields.censor_flag is not None:
            explicit_censor = parse_boolean_flag(row.get(fields.censor_flag))
        if explicit_censor is None and fields.event_flag is not None:
            event_flag = parse_boolean_flag(row.get(fields.event_flag))
            if event_flag is not None:
                explicit_censor = not event_flag
        if explicit_censor is None and fields.status is not None:
            status = parse_boolean_flag(row.get(fields.status))
            if status is not None:
                # Status words such as "censored" parse to False above.
                # A status like "event" parses to True.
                explicit_censor = not status

        if explicit_censor is True:
            is_censor = True
        elif explicit_censor is False:
            is_censor = False
        else:
            classification = self._classify_label(kind)
            if classification == "ignore":
                return
            is_censor = classification == "censor"

        if is_censor:
            self._censor_counts[time] = self._censor_counts.get(time, 0) + 1
        else:
            group = self._event_counts.get(time)
            if group is None:
                group = {}
                self._event_counts[time] = group
            group[kind] = group.get(kind, 0) + 1

    def _store(self, time: Any, cause: Any, count: int, is_censor: bool) -> None:
        try:
            if is_censor:
                self._censor_counts[time] = self._censor_counts.get(time, 0) + count
            else:
                group = self._event_counts.get(time)
                if group is None:
                    group = {}
                    self._event_counts[time] = group
                group[cause] = group.get(cause, 0) + count
        except TypeError as exc:
            raise DataValidationError("time and event type must be hashable") from exc

    def _classify_label(self, label: Any) -> str:
        if label is None or label == "":
            if self.empty_type_policy == "error":
                raise EmptyEventTypeError("empty event type is not allowed by empty_type_policy='error'")
            if self.empty_type_policy == "ignore":
                return "ignore"
            return "censor"

        if label in self._censor_values:
            return "censor"
        if isinstance(label, str):
            if label.strip().lower() in self._censor_words:
                return "censor"
        return "event"

    def _explicit_censor(self, *, observed: Any, censored: Any) -> bool | None:
        if censored is not None:
            value = parse_boolean_flag(censored)
            if value is not None:
                return value
        if observed is not None:
            value = parse_boolean_flag(observed)
            if value is not None:
                return not value
        return None

    def _resolve_dict_fields(self, row: Mapping[str, Any]) -> DictFields:
        overrides = self._field_overrides
        if overrides.time:
            time_field = overrides.time
            if time_field not in row:
                raise DataValidationError(f"configured time field {time_field!r} is missing")
        else:
            time_field = self._first_present_field(row, TIME_FIELD_ALIASES)
            if time_field is None:
                raise DataValidationError("could not find a time field in dict record")

        type_field = overrides.type or self._first_present_field(row, TYPE_FIELD_ALIASES, {time_field})
        event_field = overrides.event_flag or self._first_present_field(
            row, EVENT_FLAG_FIELD_ALIASES, {time_field, type_field}
        )
        censor_field = overrides.censor_flag or self._first_present_field(
            row, CENSOR_FLAG_FIELD_ALIASES, {time_field, type_field, event_field}
        )
        status_field = overrides.status or self._first_present_field(
            row, STATUS_FIELD_ALIASES, {time_field, type_field, event_field, censor_field}
        )
        return DictFields(
            time=time_field,
            type=type_field,
            event_flag=event_field,
            censor_flag=censor_field,
            status=status_field,
        )

    @staticmethod
    def _first_present_field(
        row: Mapping[str, Any], aliases: tuple[str, ...], excluded: set[str | None] | None = None
    ) -> str | None:
        excluded = {value for value in (excluded or set()) if value is not None}
        normalized = {_normalized_key(key): key for key in row.keys()}
        for alias in aliases:
            key = normalized.get(_normalized_key(alias))
            if key is not None and key not in excluded:
                return key
        return None

    @staticmethod
    def _validate_count(count: Any) -> int:
        try:
            value = int(count) if not isinstance(count, bool) else int(count)
        except (TypeError, ValueError) as exc:
            raise DataValidationError("count must be a nonnegative integer") from exc
        if isinstance(count, float) and not count.is_integer():
            raise DataValidationError("count must be an integer")
        if value <= 0:
            raise DataValidationError("count must be positive")
        return value

    # ------------------------------------------------------------- merging

    def merge(self, other: "CompetingRiskAccumulator") -> "CompetingRiskAccumulator":
        """Merge sparse counts from another accumulator in any chunk order."""
        if not isinstance(other, CompetingRiskAccumulator):
            raise TypeError("can only merge CompetingRiskAccumulator instances")

        for time, groups in other._event_counts.items():
            target = self._event_counts.get(time)
            if target is None:
                self._event_counts[time] = dict(groups)
                continue
            for cause, count in groups.items():
                target[cause] = target.get(cause, 0) + count

        for time, count in other._censor_counts.items():
            self._censor_counts[time] = self._censor_counts.get(time, 0) + count

        self._record_count += other._record_count
        return self

    def copy(self) -> "CompetingRiskAccumulator":
        cloned = CompetingRiskAccumulator(
            censor_labels=self._censor_values,
            censor_words=self._censor_words,
            zero_type_policy=self.zero_type_policy,
            empty_type_policy=self.empty_type_policy,
        )
        for time, groups in self._event_counts.items():
            cloned._event_counts[time] = dict(groups)
        cloned._censor_counts = dict(self._censor_counts)
        cloned._record_count = self._record_count
        return cloned

    def reset(self) -> "CompetingRiskAccumulator":
        self._event_counts.clear()
        self._censor_counts.clear()
        self._record_count = 0
        return self

    # ------------------------------------------------------------- inspection

    @property
    def record_count(self) -> int:
        return self._record_count

    @property
    def time_count(self) -> int:
        return len(set(self._event_counts) | set(self._censor_counts))

    @property
    def type_count(self) -> int:
        return len({cause for groups in self._event_counts.values() for cause in groups})

    def counts(self) -> dict[str, Any]:
        """Return a JSON-friendly deep copy of the sparse aggregate state."""
        return {
            "events": {
                str(time): {str(cause): count for cause, count in groups.items()}
                for time, groups in self._event_counts.items()
            },
            "censored": {str(time): count for time, count in self._censor_counts.items()},
        }

    def state_bytes(self) -> int:
        total = sys.getsizeof(self._event_counts) + sys.getsizeof(self._censor_counts)
        for time, groups in self._event_counts.items():
            total += sys.getsizeof(time) + sys.getsizeof(groups)
            for cause, count in groups.items():
                total += sys.getsizeof(cause) + sys.getsizeof(count)
        for time, count in self._censor_counts.items():
            total += sys.getsizeof(time) + sys.getsizeof(count)
        return total

    def result(self, **kwargs: Any) -> "CIFReport":
        from .engine import build_report

        return build_report(self, **kwargs)

    def __len__(self) -> int:
        return self._record_count

    def __repr__(self) -> str:
        return (
            "CompetingRiskAccumulator("
            f"records={self._record_count}, times={self.time_count}, types={self.type_count})"
        )
