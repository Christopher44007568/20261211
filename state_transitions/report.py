"""Immutable-ish report objects and JSON serialization."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .confidence import WilsonInterval, wilson_interval
from .errors import MappingConflictError
from .states import sort_labels


@dataclass(frozen=True)
class EdgeReport:
    source: Any
    target: Any
    count: int
    probability: float | None
    confidence_lower: float | None
    confidence_upper: float | None
    confidence_center: float | None
    confidence_status: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "target": self.target,
            "count": self.count,
            "probability": self.probability,
            "confidence_interval": {
                "method": "wilson_score",
                "lower": self.confidence_lower,
                "upper": self.confidence_upper,
                "center": self.confidence_center,
            },
            "confidence_status": self.confidence_status,
        }


@dataclass
class TransitionReport:
    """Sparse edge counts plus full deterministic matrices.

    The internal accumulator stores only observed ``(source, target)`` pairs.
    The report materializes a row for every observed endpoint and fills absent
    pairs with zero counts and null probabilities.
    """

    states: list[Any]
    edge_count: int
    transition_count: int
    row_totals: dict[Any, int]
    count_matrix: dict[Any, dict[Any, int]]
    probability_matrix: dict[Any, dict[Any, float | None]]
    edges: list[EdgeReport] = field(default_factory=list)
    missing_count: int = 0
    sequence_count: int = 0
    empty_sequence_count: int = 0
    duplicate_event_count: int = 0
    shard_count: int = 0
    confidence_level: float = 0.95
    min_row_support: int = 30
    confidence_rows: dict[Any, dict[str, Any]] = field(default_factory=dict)
    status: str = "ok"

    @property
    def state_count(self) -> int:
        return len(self.states)

    @property
    def distinct_edge_count(self) -> int:
        return self.edge_count

    @property
    def confidence_state(self) -> str:
        """Summarize support across source rows.

        The value is derived only from integer row totals, so shard order,
        checkpoint recovery and label renaming cannot change it.
        """

        if self.transition_count == 0:
            return "empty"
        statuses = [row["confidence_status"] for row in self.confidence_rows.values()]
        if all(status == "supported" for status in statuses):
            return "supported"
        if any(status == "supported" for status in statuses):
            return "mixed_support"
        return "low_support"

    def edge_count_for(self, source: Any, target: Any) -> int:
        return self.count_matrix.get(source, {}).get(target, 0)

    def probability(self, source: Any, target: Any) -> float | None:
        return self.probability_matrix.get(source, {}).get(target)

    def row_probabilities(self, source: Any) -> dict[Any, float | None]:
        return self.probability_matrix.get(source, {})

    def renamed(self, rename_map: dict[Any, Any], *, collapse: bool = False) -> "TransitionReport":
        """Return a report with state labels renamed.

        Counts and probabilities are copied without recalculation. A normal
        rename is one-to-one; collisions are rejected unless ``collapse=True``
        explicitly requests merging renamed states.
        """

        old_states = self.states
        new_states: list[Any] = []
        seen: dict[Any, Any] = {}

        for old in old_states:
            new = rename_map.get(old, old)
            if new in seen and seen[new] != old and not collapse:
                raise MappingConflictError(
                    f"rename maps {seen[new]!r} and {old!r} to the same label {new!r}"
                )
            seen.setdefault(new, old)
            if new not in new_states:
                new_states.append(new)

        new_count_matrix: dict[Any, dict[Any, int]] = {state: {} for state in new_states}
        new_probability_matrix: dict[Any, dict[Any, float | None]] = {
            state: {} for state in new_states
        }
        new_row_totals: dict[Any, int] = {state: 0 for state in new_states}

        for old_source, row in self.count_matrix.items():
            new_source = rename_map.get(old_source, old_source)
            new_count_matrix.setdefault(new_source, {})
            new_probability_matrix.setdefault(new_source, {})
            new_row_totals.setdefault(new_source, 0)
            new_row_totals[new_source] += self.row_totals[old_source]

            for old_target, count in row.items():
                new_target = rename_map.get(old_target, old_target)
                new_count_matrix[new_source][new_target] = (
                    new_count_matrix[new_source].get(new_target, 0) + count
                )
                if collapse and new_target in new_probability_matrix[new_source]:
                    old_probability = self.probability_matrix[old_source][old_target]
                    # Merging destinations changes the denominator composition;
                    # probabilities are regenerated below from merged counts.
                    _ = old_probability
                new_probability_matrix[new_source][new_target] = None

        for source, row in new_count_matrix.items():
            total = new_row_totals[source]
            for target, count in row.items():
                new_probability_matrix[source][target] = count / total if total else None

        sorted_new_states = sort_labels(new_states)
        ordered_new_index = {state: index for index, state in enumerate(sorted_new_states)}
        new_edges: list[EdgeReport] = []
        for source in sorted_new_states:
            total = new_row_totals[source]
            for target in sorted_new_states:
                count = new_count_matrix[source].get(target, 0)
                if count <= 0:
                    continue
                interval = wilson_interval(count, total, self.confidence_level)
                status = (
                    "no_outgoing_transitions"
                    if total == 0
                    else ("low_support" if total < self.min_row_support else "supported")
                )
                new_edges.append(
                    EdgeReport(
                        source=source,
                        target=target,
                        count=count,
                        probability=count / total if total else None,
                        confidence_lower=interval.lower,
                        confidence_upper=interval.upper,
                        confidence_center=interval.center,
                        confidence_status=status,
                    )
                )
        new_edges.sort(key=lambda edge: (ordered_new_index[edge.source], ordered_new_index[edge.target]))
        new_confidence_rows = {
            source: {
                "support": new_row_totals[source],
                "incoming_support": sum(
                    new_count_matrix[other].get(source, 0) for other in sorted_new_states
                ),
                "confidence_status": (
                    "no_outgoing_transitions"
                    if new_row_totals[source] == 0
                    else (
                        "low_support"
                        if new_row_totals[source] < self.min_row_support
                        else "supported"
                    )
                ),
                "confidence_level": self.confidence_level,
            }
            for source in sorted_new_states
        }

        return TransitionReport(
            states=sorted_new_states,
            edge_count=len(new_edges),
            transition_count=self.transition_count,
            row_totals=new_row_totals,
            count_matrix={
                source: {target: row.get(target, 0) for target in sorted_new_states}
                for source, row in new_count_matrix.items()
            },
            probability_matrix={
                source: {target: row.get(target) for target in sorted_new_states}
                for source, row in new_probability_matrix.items()
            },
            edges=new_edges,
            missing_count=self.missing_count,
            sequence_count=self.sequence_count,
            empty_sequence_count=self.empty_sequence_count,
            duplicate_event_count=self.duplicate_event_count,
            shard_count=self.shard_count,
            confidence_level=self.confidence_level,
            min_row_support=self.min_row_support,
            confidence_rows=new_confidence_rows,
            status=self.status,
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "confidence_state": self.confidence_state,
            "state_count": len(self.states),
            "states": list(self.states),
            "distinct_edge_count": self.edge_count,
            "transition_count": self.transition_count,
            "missing_count": self.missing_count,
            "sequence_count": self.sequence_count,
            "empty_sequence_count": self.empty_sequence_count,
            "duplicate_event_count": self.duplicate_event_count,
            "shard_count": self.shard_count,
            "row_totals": dict(self.row_totals),
            "count_matrix": self.count_matrix,
            "probability_matrix": self.probability_matrix,
            "confidence": {
                "method": "wilson_score",
                "level": self.confidence_level,
                "min_row_support": self.min_row_support,
                "overall_status": self.confidence_state,
                "rows": self.confidence_rows,
                "edges": [edge.as_dict() for edge in self.edges],
            },
            "edges": [edge.as_dict() for edge in self.edges],
        }

    def to_json(self, *, indent: int | None = 2, ensure_ascii: bool = False) -> str:
        import json

        return json.dumps(self.as_dict(), ensure_ascii=ensure_ascii, indent=indent, allow_nan=False)


def build_report(
    *,
    labels: list[Any],
    id_by_label: dict[Any, int],
    edges: dict[int, int],
    out_totals: list[int],
    in_totals: list[int],
    transition_count: int,
    missing_count: int,
    sequence_count: int,
    empty_sequence_count: int,
    duplicate_event_count: int,
    shard_count: int,
    confidence_level: float,
    min_row_support: int,
) -> TransitionReport:
    """Construct the deterministic report from sparse accumulator state."""

    states = sort_labels(labels)
    ordered_index = {label: index for index, label in enumerate(states)}

    count_matrix: dict[Any, dict[Any, int]] = {
        source: {target: 0 for target in states} for source in states
    }
    probability_matrix: dict[Any, dict[Any, float | None]] = {
        source: {target: None for target in states} for source in states
    }
    row_totals: dict[Any, int] = {label: out_totals[id_by_label[label]] for label in states}

    edge_reports: list[EdgeReport] = []
    packed_shift = 32
    packed_mask = (1 << packed_shift) - 1

    for packed_edge, count in edges.items():
        source_id = packed_edge >> packed_shift
        target_id = packed_edge & packed_mask
        source = labels[source_id]
        target = labels[target_id]
        count_matrix[source][target] = count
        total = out_totals[source_id]
        probability = count / total if total else None
        interval: WilsonInterval = wilson_interval(count, total, confidence_level)
        status = (
            "no_outgoing_transitions"
            if total == 0
            else ("low_support" if total < min_row_support else "supported")
        )
        probability_matrix[source][target] = probability
        edge_reports.append(
            EdgeReport(
                source=source,
                target=target,
                count=count,
                probability=probability,
                confidence_lower=interval.lower,
                confidence_upper=interval.upper,
                confidence_center=interval.center,
                confidence_status=status,
            )
        )

    for source in states:
        total = row_totals[source]
        for target in states:
            count = count_matrix[source][target]
            probability_matrix[source][target] = count / total if total > 0 else None

    confidence_rows = {
        source: {
            "support": row_totals[source],
            "incoming_support": in_totals[id_by_label[source]],
            "confidence_status": (
                "no_outgoing_transitions"
                if row_totals[source] == 0
                else ("low_support" if row_totals[source] < min_row_support else "supported")
            ),
            "confidence_level": confidence_level,
        }
        for source in states
    }

    if transition_count == 0:
        status = "empty_transitions" if not states else "single_state_or_no_adjacent_pair"
    elif any(row["confidence_status"] == "low_support" for row in confidence_rows.values()):
        status = "ok_with_low_support_rows"
    else:
        status = "ok"

    edge_reports.sort(key=lambda edge: (ordered_index[edge.source], ordered_index[edge.target]))

    return TransitionReport(
        states=states,
        edge_count=len(edges),
        transition_count=transition_count,
        row_totals=row_totals,
        count_matrix=count_matrix,
        probability_matrix=probability_matrix,
        edges=edge_reports,
        missing_count=missing_count,
        sequence_count=sequence_count,
        empty_sequence_count=empty_sequence_count,
        duplicate_event_count=duplicate_event_count,
        shard_count=shard_count,
        confidence_level=confidence_level,
        min_row_support=min_row_support,
        confidence_rows=confidence_rows,
        status=status,
    )
