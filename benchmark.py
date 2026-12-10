"""End-to-end mapping and gradient-return benchmark."""

from __future__ import annotations

import argparse
import random
import sys
import time
import tracemalloc
from dataclasses import dataclass

from multilabel_mapping import MultiLabelMapper, route_class_gradients


@dataclass(frozen=True)
class BenchmarkResult:
    samples: int
    classes: int
    nodes: int
    repeats: int
    route_passes: int
    unmerged_seconds: float
    fused_seconds: float
    speedup: float
    unmerged_bytes: int
    fused_bytes: int
    space_growth: float


def make_workload(
    samples: int, classes: int, duplicate_rate: float, nodes: int
) -> tuple[list[tuple[int, list[int | None]]], list[int]]:
    rng = random.Random(20261211)
    workload = []
    shard_ids = []
    for row in range(samples):
        sample_id = row if rng.random() >= duplicate_rate else rng.randrange(row + 1)
        labels = [
            None if rng.random() < 0.25 else rng.randrange(2)
            for _ in range(classes)
        ]
        workload.append((sample_id, labels))
        shard_ids.append(rng.randrange(nodes))
    return workload, shard_ids


def unmerged_end_to_end(
    samples: list[tuple[int, list[int | None]]],
    shard_ids: list[int],
    classes: int,
    gradients: list[list[float]],
    route_passes: int = 1,
) -> tuple[
    tuple[int, ...],
    tuple[tuple[tuple[int, ...], ...], ...],
    tuple[dict[int, list[float]], ...],
]:
    """Independent class scans followed by independent gradient routing."""

    seen: set[int] = set()
    unique_ids: list[int] = []
    unique_rows: list[list[int | None]] = []
    unique_shards: list[int] = []
    for (sample_id, labels), shard_id in zip(samples, shard_ids):
        if sample_id not in seen:
            seen.add(sample_id)
            unique_ids.append(sample_id)
            unique_rows.append(labels)
            unique_shards.append(shard_id)

    sample_shard = dict(zip(unique_ids, unique_shards))
    class_identities = []
    routed_gradients = []
    for class_id in range(classes):
        identities = []
        node_segments: dict[int, list[tuple[int, int]]] = {}
        for sample_id, labels, shard_id in zip(
            unique_ids, unique_rows, unique_shards
        ):
            label = labels[class_id]
            if label is not None:
                identities.append(sample_id)
                node_segments.setdefault(shard_id, []).append(
                    (sample_id, label)
                )

        class_gradient = gradients[class_id]
        routed = None
        for _ in range(route_passes):
            routed = {}
            for position, sample_id in enumerate(identities):
                shard_id = sample_shard[sample_id]
                routed.setdefault(shard_id, []).append(class_gradient[position])
        class_identities.append(tuple(identities))
        routed_gradients.append(tuple(sorted(routed.items())))
    return tuple(unique_ids), tuple(class_identities), tuple(routed_gradients)


def fused_end_to_end(
    samples: list[tuple[int, list[int | None]]],
    shard_ids: list[int],
    classes: int,
    gradients: list[list[float]],
    route_passes: int = 1,
):
    table = MultiLabelMapper(classes).build(
        samples, shard_ids, build_gradient_segments=True
    )
    routed = None
    for _ in range(route_passes):
        routed = tuple(
            (class_id, route_class_gradients(table, class_id, gradients[class_id]))
            for class_id in range(classes)
        )
    return table, routed


def minimum_time(callable_object, repeats: int) -> tuple[float, object]:
    output = callable_object()
    durations = []
    for _ in range(repeats):
        start = time.perf_counter()
        output = callable_object()
        durations.append(time.perf_counter() - start)
    return min(durations), output


def retained_bytes(callable_object) -> tuple[int, object]:
    tracemalloc.start()
    tracemalloc.reset_peak()
    output = callable_object()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return peak, output


def assert_same_result(
    workload: list[tuple[int, list[int | None]]],
    shard_ids: list[int],
    classes: int,
    gradients: list[list[float]],
    route_passes: int,
) -> None:
    unmerged_ids, unmerged_identities, unmerged_routes = unmerged_end_to_end(
        workload, shard_ids, classes, gradients, route_passes
    )
    table, fused_routes = fused_end_to_end(
        workload, shard_ids, classes, gradients, route_passes
    )
    if unmerged_ids != tuple(table.sample_ids):
        raise AssertionError("deduplicated sample identities differ")
    if unmerged_identities != tuple(
        tuple(mapping.sample_ids) for mapping in table.class_mappings
    ):
        raise AssertionError("per-class sample identities differ")

    for class_id, expected_route in enumerate(unmerged_routes):
        actual = fused_routes[class_id][1]
        for shard_id, expected_values in expected_route:
            if any(
                abs(actual[shard_id][offset] - value) > 1e-12
                for offset, value in enumerate(expected_values)
            ):
                raise AssertionError(f"gradient route differs for class {class_id}")


def run_benchmark(
    samples: int, classes: int, nodes: int, repeats: int, route_passes: int
) -> BenchmarkResult:
    workload, shard_ids = make_workload(samples, classes, 0.2, nodes)
    rng = random.Random(90261211)
    # Build from the mapper so the gradient vector length exactly follows the
    # deduplicated table's valid counts.
    reference_table = MultiLabelMapper(classes).build(workload)
    gradients = [
        [rng.uniform(-1.0, 1.0) for _ in range(mapping.valid_count)]
        for mapping in reference_table.class_mappings
    ]
    assert_same_result(workload, shard_ids, classes, gradients, route_passes)

    unmerged_seconds, _ = minimum_time(
        lambda: unmerged_end_to_end(workload, shard_ids, classes, gradients, route_passes),
        repeats,
    )
    fused_seconds, _ = minimum_time(
        lambda: fused_end_to_end(workload, shard_ids, classes, gradients, route_passes),
        repeats,
    )
    unmerged_bytes, _ = retained_bytes(
        lambda: unmerged_end_to_end(workload, shard_ids, classes, gradients, route_passes)
    )
    fused_bytes, _ = retained_bytes(
        lambda: fused_end_to_end(workload, shard_ids, classes, gradients, route_passes)
    )

    return BenchmarkResult(
        samples=samples,
        classes=classes,
        nodes=nodes,
        repeats=repeats,
        route_passes=route_passes,
        unmerged_seconds=unmerged_seconds,
        fused_seconds=fused_seconds,
        speedup=unmerged_seconds / fused_seconds,
        unmerged_bytes=unmerged_bytes,
        fused_bytes=fused_bytes,
        space_growth=(fused_bytes - unmerged_bytes) / unmerged_bytes,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=12_000)
    parser.add_argument("--classes", type=int, default=16)
    parser.add_argument("--nodes", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--route-passes", type=int, default=24)
    args = parser.parse_args()
    if (
        args.samples <= 0
        or args.classes <= 0
        or args.nodes <= 0
        or args.repeats <= 0 or args.route_passes <= 0
    ):
        parser.error("samples, classes, nodes, and repeats must be positive")

    result = run_benchmark(
        args.samples, args.classes, args.nodes, args.repeats, args.route_passes
    )
    print(f"samples: {result.samples}")
    print(f"classes: {result.classes}")
    print(f"nodes: {result.nodes}")
    print(f"route passes: {result.route_passes}")
    print(f"unmerged seconds: {result.unmerged_seconds:.6f}")
    print(f"fused seconds: {result.fused_seconds:.6f}")
    print(f"speedup: {result.speedup:.2f}x")
    print(f"unmerged retained bytes: {result.unmerged_bytes}")
    print(f"fused retained bytes: {result.fused_bytes}")
    print(f"additional space: {result.space_growth:.2%}")

    if result.speedup < 2.0:
        return 2
    if result.space_growth >= 0.10:
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
