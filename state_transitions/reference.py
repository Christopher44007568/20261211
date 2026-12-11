"""Independent exact reference used by acceptance differential tests."""

from __future__ import annotations

from collections import defaultdict
from fractions import Fraction
from typing import Any, Iterable, Mapping

from .states import is_missing_value


def reference_transition_counts(
    sequences: Iterable[Iterable[Any]],
    *,
    missing_policy: str = "break",
    missing_values: Iterable[Any] | None = None,
    mappings: Mapping[int, Mapping[Any, Any]] | None = None,
) -> tuple[dict[tuple[Any, Any], int], dict[Any, int], set[Any], int]:
    """Compute a plain-dictionary reference exactly as the written contract."""

    extra = frozenset(missing_values or ())
    edge_counts: dict[tuple[Any, Any], int] = defaultdict(int)
    source_totals: dict[Any, int] = defaultdict(int)
    states: set[Any] = set()
    missing_count = 0

    for sequence_index, sequence in enumerate(sequences):
        mapping = mappings.get(sequence_index) if mappings else None
        previous: Any = None
        has_previous = False
        for raw_state in sequence:
            value = mapping.get(raw_state, raw_state) if mapping is not None else raw_state
            if is_missing_value(value, extra):
                missing_count += 1
                if missing_policy == "error":
                    raise ValueError("missing state in reference sequence")
                if missing_policy == "explicit":
                    value = None
                else:
                    has_previous = False
                    continue

            states.add(value)
            if has_previous:
                edge_counts[(previous, value)] += 1
                source_totals[previous] += 1
            previous = value
            has_previous = True

    return dict(edge_counts), dict(source_totals), states, missing_count


def exact_probability(count: int, total: int) -> Fraction | None:
    if total == 0:
        return None
    return Fraction(count, total)


def compare_reports(
    actual,
    reference_edges: dict[tuple[Any, Any], int],
    reference_totals: dict[Any, int],
    *,
    probability_tolerance: float = 1e-12,
) -> list[str]:
    """Compare every edge count and probability, not only row sums."""

    errors: list[str] = []
    actual_edges = {(edge.source, edge.target): edge.count for edge in actual.edges}

    if set(actual_edges) != set(reference_edges):
        missing = sorted(set(reference_edges) - set(actual_edges), key=repr)
        extra = sorted(set(actual_edges) - set(reference_edges), key=repr)
        if missing:
            errors.append(f"missing edges: {missing[:10]}")
        if extra:
            errors.append(f"extra edges: {extra[:10]}")

    for edge_key, expected_count in reference_edges.items():
        actual_count = actual_edges.get(edge_key, 0)
        if actual_count != expected_count:
            errors.append(
                f"edge {edge_key!r}: expected count {expected_count}, got {actual_count}"
            )
            continue
        source = edge_key[0]
        expected_total = reference_totals[source]
        expected_probability = expected_count / expected_total
        actual_probability = actual.probability(source, edge_key[1])
        if (
            actual_probability is None
            or abs(actual_probability - expected_probability) > probability_tolerance
        ):
            errors.append(
                f"edge {edge_key!r}: expected probability {expected_probability!r}, "
                f"got {actual_probability!r}"
            )

    for source, expected_total in reference_totals.items():
        actual_total = actual.row_totals.get(source, 0)
        if actual_total != expected_total:
            errors.append(
                f"source {source!r} total: expected {expected_total}, got {actual_total}"
            )

    return errors
