"""Streaming confusion-count accumulator for grouped fairness rates."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, Iterator

from .errors import GroupTypeError, InvalidLabelError, MissingGroupError
from .records import (
    coerce_binary,
    coerce_weight,
    is_missing_scalar,
    normalize_group,
    resolve_mapping_fields,
)


class EqualOpportunityAccumulator:
    """Maintain one sparse 2x2 confusion table per observed group.

    Cell order is ``[true_negative, false_positive, false_negative, true_positive]``.
    Counts are additive integers, so shard arrival order and within-shard row
    order cannot affect the final rates.
    """

    def __init__(self):
        self.counts: dict[Any, list[int]] = {}
        self.record_count = 0
        self._group_type: type | None = None

    @property
    def group_count(self) -> int:
        return len(self.counts)

    def _check_group_type(self, group: Any) -> None:
        group_type = type(group)
        if self._group_type is None:
            self._group_type = group_type
        elif group_type is not self._group_type:
            raise GroupTypeError(
                f"mixed group label types are invalid: {self._group_type.__name__} "
                f"and {group_type.__name__}"
            )

    def _add_validated(self, group: Any, actual: Any, prediction: Any, weight: int = 1) -> None:
        actual_value = coerce_binary(actual, "actual label")
        prediction_value = coerce_binary(prediction, "prediction")
        weight_value = coerce_weight(weight)
        if weight_value == 0:
            return

        previous_group_type = self._group_type
        previous_record_count = self.record_count
        previous_cell = None
        created_cell = False

        if is_missing_scalar(group):
            raise MissingGroupError(
                "group label is missing and must not be merged into another group"
            )
        else:
            group = normalize_group(group)

        try:
            self._check_group_type(group)
            cell = self.counts.get(group)
            if cell is None:
                cell = [0, 0, 0, 0]
                self.counts[group] = cell
                created_cell = True
            else:
                previous_cell = cell.copy()

            cell[(actual_value << 1) | prediction_value] += weight_value
            self.record_count += weight_value
        except Exception:
            self._group_type = previous_group_type
            self.record_count = previous_record_count
            if created_cell:
                self.counts.pop(group, None)
            elif previous_cell is not None:
                self.counts[group] = previous_cell
            raise

    def update(self, records: Iterable[Any], *, schema: str = "auto",
               columns: dict[str, str] | None = None) -> "EqualOpportunityAccumulator":
        """Add one shard or any iterable of records and return this accumulator."""
        iterator = iter(records)
        try:
            first = next(iterator)
        except StopIteration:
            return self

        if schema == "auto":
            if isinstance(first, Mapping):
                record_kind = "mapping"
            elif isinstance(first, (tuple, list)):
                record_kind = f"sequence-{len(first)}"
            else:
                raise InvalidLabelError(
                    f"unsupported record type {type(first).__name__}"
                )
        else:
            record_kind = schema

        stream = _chain(first, iterator)
        if record_kind == "mapping":
            self._update_with_validation(stream, columns, is_mapping=True)
        elif record_kind in ("sequence-3", "triple"):
            self._update_triples(stream)
        elif record_kind in ("sequence-4", "weighted"):
            self._update_with_validation(stream, columns, is_mapping=False)
        else:
            raise InvalidLabelError(f"unsupported schema {schema!r}")
        return self

    def add(
        self, group: Any, actual: Any, prediction: Any, weight: int = 1
    ) -> "EqualOpportunityAccumulator":
        """Add one explicitly supplied record."""
        self._add_validated(group, actual, prediction, weight)
        return self

    def _update_triples(self, rows: Iterable[tuple[Any, Any, Any]]) -> None:
        local_counts = self.counts
        local_record_count = self.record_count
        original_record_count = self.record_count
        original_group_type = self._group_type
        previous_cells: dict[Any, list[int]] = {}
        created_groups: list[Any] = []

        try:
            for row in rows:
                if len(row) != 3:
                    raise InvalidLabelError(f"triple records must have length 3, got {len(row)}")
                group, actual, prediction = row
                valid_actual = (
                    not isinstance(actual, bool)
                    and (
                        actual in (0, 1)
                        or (isinstance(actual, float) and actual in (0.0, 1.0))
                    )
                )
                if not valid_actual:
                    raise InvalidLabelError(f"actual label must be 0 or 1, got {actual!r}")
                valid_prediction = (
                    not isinstance(prediction, bool)
                    and (
                        prediction in (0, 1)
                        or (isinstance(prediction, float) and prediction in (0.0, 1.0))
                    )
                )
                if not valid_prediction:
                    raise InvalidLabelError(f"prediction must be 0 or 1, got {prediction!r}")
                actual_value = int(actual)
                prediction_value = int(prediction)

                if group is None or group == "" or group != group:
                    raise MissingGroupError(
                        "group label is missing and must not be merged into another group"
                    )
                else:
                    try:
                        hash(group)
                    except TypeError as exc:
                        raise MissingGroupError(
                            f"group label must be hashable, got {type(group).__name__}"
                        ) from exc
                    group_type = type(group)
                    if self._group_type is None:
                        self._group_type = group_type
                    elif group_type is not self._group_type:
                        raise GroupTypeError(
                            f"mixed group label types are invalid: "
                            f"{self._group_type.__name__} and {group_type.__name__}"
                        )

                cell = local_counts.get(group)
                if cell is None:
                    cell = [0, 0, 0, 0]
                    local_counts[group] = cell
                    created_groups.append(group)
                elif group not in previous_cells:
                    previous_cells[group] = cell.copy()
                cell[(actual_value << 1) | prediction_value] += 1
                local_record_count += 1
        except Exception:
            for previous_group, previous_cell in previous_cells.items():
                local_counts[previous_group] = previous_cell
            for group in created_groups:
                local_counts.pop(group, None)
            self._group_type = original_group_type
            self.record_count = original_record_count
            raise

        self.record_count = local_record_count

    def _update_with_validation(self, rows: Iterable[Any], columns: dict[str, str] | None,
                                *, is_mapping: bool) -> None:
        staging = EqualOpportunityAccumulator()
        staging._group_type = self._group_type
        for row in rows:
            if is_mapping:
                fields = resolve_mapping_fields(row, columns)
                group = row[fields["group"]]
                actual = row[fields["actual"]]
                prediction = row[fields["prediction"]]
                weight_key = fields["weight"]
                weight = row[weight_key] if weight_key is not None else 1
            else:
                if len(row) != 4:
                    raise InvalidLabelError(
                        f"weighted records must have length 4, got {len(row)}"
                    )
                group, actual, prediction, weight = row
            staging._add_validated(group, actual, prediction, weight)
        self.merge(staging)

    def merge(self, other: "EqualOpportunityAccumulator") -> "EqualOpportunityAccumulator":
        """Merge another accumulator built from a disjoint or duplicate-free shard."""
        if other._group_type is not None and self._group_type is not None and (
            other._group_type is not self._group_type
        ):
            raise GroupTypeError("cannot merge accumulators with different group label types")
        if self._group_type is None:
            self._group_type = other._group_type

        for group, other_cell in other.counts.items():
            cell = self.counts.get(group)
            if cell is None:
                self.counts[group] = other_cell.copy()
            else:
                for index in range(4):
                    cell[index] += other_cell[index]

        self.record_count += other.record_count
        return self

    def copy(self) -> "EqualOpportunityAccumulator":
        cloned = EqualOpportunityAccumulator()
        cloned.counts = {group: cell.copy() for group, cell in self.counts.items()}
        cloned.record_count = self.record_count
        cloned._group_type = self._group_type
        return cloned

    def state_bytes(self) -> int:
        import sys

        total = sys.getsizeof(self.counts)
        for group, cell in self.counts.items():
            total += sys.getsizeof(group) + sys.getsizeof(cell)
            total += sum(sys.getsizeof(value) for value in cell)
        return total


def _chain(first: Any, rest: Iterator[Any]) -> Iterable[Any]:
    yield first
    yield from rest
