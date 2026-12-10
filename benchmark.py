"""Communication and latency checks for the sharded gradient path."""

from __future__ import annotations

import argparse
import random
import time
from dataclasses import dataclass

from dynamic_gradient_clipping import (
    DynamicGradientClipper,
    decode_float64_shard,
    decode_shard,
    encode_shard,
    pack_float64_shard,
    sharded_step,
)


@dataclass(frozen=True)
class BenchmarkResult:
    element_count: int
    shard_count: int
    original_bytes: int
    optimized_bytes: int
    communication_saving: float
    original_seconds: float
    optimized_seconds: float
    latency_ratio: float
    max_relative_deviation: float
    max_absolute_deviation: float
    trajectory_ok: bool
    clipped_branch_matches: bool


def _step_with_codec(
    params: list[float],
    shards: list[list[float]],
    learning_rate: float,
    clipper: DynamicGradientClipper,
    *,
    compressed: bool,
) -> list[float]:
    if compressed:
        messages = [encode_shard(shard) for shard in shards]
        gradient: list[float] = []
        for message in messages:
            gradient.extend(decode_shard(message))
    else:
        messages = [pack_float64_shard(shard) for shard in shards]
        gradient = []
        for message in messages:
            gradient.extend(decode_float64_shard(message))

    clipped = clipper.clip(gradient)
    return [param - learning_rate * grad for param, grad in zip(params, clipped)]


def _measure(callable_object, repeats: int) -> tuple[float, object]:
    output = callable_object()
    durations = []
    for _ in range(repeats):
        start = time.perf_counter()
        output = callable_object()
        durations.append(time.perf_counter() - start)
    return min(durations), output


def run_benchmark(
    elements: int,
    shard_count: int,
    repeats: int,
    hdr_positions: int = 0,
) -> BenchmarkResult:
    rng = random.Random(20261211)
    base = [rng.gauss(0.0, 1.0) for _ in range(elements)]

    # Include a burst outlier and exact zeros in the timed workload.
    burst_positions = rng.sample(range(elements), min(16, elements))
    for position in burst_positions[:8]:
        base[position] = rng.choice((-1.0, 1.0)) * 10_000.0
    for position in burst_positions[8:]:
        base[position] = 0.0

    if hdr_positions:
        hdr_indexes = rng.sample(
            range(elements), min(hdr_positions, elements)
        )
        for index, position in enumerate(hdr_indexes):
            base[position] = 1.0e300 if index % 2 == 0 else 1.0e-300

    boundaries = [
        index * elements // shard_count for index in range(shard_count + 1)
    ]
    shards = [base[left:right] for left, right in zip(boundaries, boundaries[1:])]
    params = [rng.uniform(-1.0, 1.0) for _ in range(elements)]
    clipper = DynamicGradientClipper()

    original_seconds, original_params = _measure(
        lambda: _step_with_codec(
            params, shards, 0.01, clipper, compressed=False
        ),
        repeats,
    )
    optimized_seconds, optimized_params = _measure(
        lambda: _step_with_codec(
            params, shards, 0.01, clipper, compressed=True
        ),
        repeats,
    )

    trajectory = sharded_step(params, shards, 0.01, clipper)
    if optimized_params != trajectory.params:
        raise RuntimeError("benchmark path and checked sharded path diverged")

    latency_ratio = optimized_seconds / original_seconds
    return BenchmarkResult(
        element_count=elements,
        shard_count=shard_count,
        original_bytes=trajectory.reference_communication_bytes,
        optimized_bytes=trajectory.communication_bytes,
        communication_saving=trajectory.communication_saving,
        original_seconds=original_seconds,
        optimized_seconds=optimized_seconds,
        latency_ratio=latency_ratio,
        max_relative_deviation=trajectory.max_relative_deviation,
        max_absolute_deviation=trajectory.max_absolute_deviation,
        trajectory_ok=trajectory.trajectory_ok,
        clipped_branch_matches=trajectory.clipped_branch_matches,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--elements", type=int, default=50_000)
    parser.add_argument("--shards", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--hdr-positions", type=int, default=0)
    args = parser.parse_args()

    if args.elements <= 0 or args.shards <= 0 or args.repeats <= 0:
        parser.error("elements, shards, and repeats must be positive")
    if args.shards > args.elements:
        parser.error("shards cannot exceed element count")

    result = run_benchmark(
        args.elements,
        args.shards,
        args.repeats,
        args.hdr_positions,
    )
    print(f"elements: {result.element_count}")
    print(f"shards: {result.shard_count}")
    print(f"HDR positions: {args.hdr_positions}")
    print(f"original bytes: {result.original_bytes}")
    print(f"optimized bytes: {result.optimized_bytes}")
    print(f"communication saving: {result.communication_saving:.4%}")
    print(f"original step seconds: {result.original_seconds:.6f}")
    print(f"optimized step seconds: {result.optimized_seconds:.6f}")
    print(f"latency ratio: {result.latency_ratio:.4f}x")
    print(f"max relative deviation: {result.max_relative_deviation:.3e}")
    print(f"max absolute deviation: {result.max_absolute_deviation:.3e}")
    print(f"trajectory gate passed: {result.trajectory_ok}")
    print(f"clipping branches match: {result.clipped_branch_matches}")

    if not result.trajectory_ok:
        return 1
    if result.communication_saving < 0.40:
        return 2
    if result.latency_ratio > 1.2:
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
