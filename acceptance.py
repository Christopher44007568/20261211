"""Acceptance checks for valid-label identity, counts, and gradients."""

from __future__ import annotations

import math
import random

from multilabel_mapping import (
    MultiLabelMapper,
    binary_sigmoid_gradients,
    route_class_gradients,
)


TOLERANCE = 1e-6


def build_stress_table() -> tuple:
    rng = random.Random(20261211)
    samples = []
    shard_ids = []
    for row in range(2_000):
        sample_id = row if rng.random() >= 0.25 else rng.randrange(row + 1)
        labels = [
            None
            if rng.random() < 0.25
            else (0 if rng.random() < 0.45 else 1)
            for _ in range(12)
        ]
        samples.append((sample_id, labels))
        shard_ids.append(rng.randrange(4))
    return (
        MultiLabelMapper(12).build(
            samples, shard_ids, build_gradient_segments=True
        ),
        samples,
        shard_ids,
    )


def check_identities_and_counts() -> None:
    table, samples, _ = build_stress_table()
    first_seen = {}
    for sample_id, labels in samples:
        first_seen.setdefault(sample_id, labels)

    assert tuple(table.sample_ids) == tuple(first_seen)
    assert table.dropped_duplicate_count == len(samples) - len(first_seen)
    for class_id, mapping in enumerate(table.class_mappings):
        expected_ids = tuple(
            sample_id
            for sample_id, labels in first_seen.items()
            if labels[class_id] is not None
        )
        expected_targets = tuple(
            labels[class_id]
            for sample_id, labels in first_seen.items()
            if labels[class_id] is not None
        )
        assert tuple(mapping.sample_ids) == expected_ids
        assert tuple(mapping.targets) == expected_targets
        assert mapping.valid_count == len(expected_ids)
        assert mapping.negative_count == expected_targets.count(0)
        assert mapping.positive_count == expected_targets.count(1)


def check_gradient_segments() -> None:
    table, _, _ = build_stress_table()
    rng = random.Random(11262026)
    for class_id, mapping in enumerate(table.class_mappings):
        gradients = tuple(
            rng.uniform(-2.0, 2.0) for _ in range(mapping.valid_count)
        )
        routed = route_class_gradients(table, class_id, gradients)
        covered = []
        for segment in table.segments_for_class(class_id):
            positions = segment.positions or range(segment.start, segment.stop)
            values = routed[segment.shard_id]
            for offset, position in enumerate(positions):
                assert abs(values[offset] - gradients[position]) <= TOLERANCE
                covered.append(position)
        assert sorted(covered) == list(range(mapping.valid_count))


def check_bce_gradients() -> None:
    table, _, _ = build_stress_table()
    rng = random.Random(771226)
    for class_id, mapping in enumerate(table.class_mappings):
        if mapping.valid_count == 0:
            assert binary_sigmoid_gradients(table, class_id, ()) == ()
            continue
        logits = tuple(
            rng.uniform(-10.0, 10.0) for _ in range(mapping.valid_count)
        )
        gradients = binary_sigmoid_gradients(table, class_id, logits)
        assert len(gradients) == mapping.valid_count
        expected = tuple(
            (1.0 / (1.0 + math.exp(-logit)) - target)
            / mapping.valid_count
            for logit, target in zip(logits, mapping.targets)
        )
        assert all(
            abs(actual - wanted) <= TOLERANCE
            for actual, wanted in zip(gradients, expected)
        )
        assert all(abs(value) <= 1.0 / mapping.valid_count + TOLERANCE
                   for value in gradients)


def main() -> int:
    check_identities_and_counts()
    check_gradient_segments()
    check_bce_gradients()
    print("all acceptance checks passed within 1e-6")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
