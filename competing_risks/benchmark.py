"""Deterministic throughput benchmarks for the streaming update path."""

from __future__ import annotations
import gc
import random
import statistics
import time
from typing import Any

from .accumulator import CompetingRiskAccumulator


def make_mixed_records(
    count: int,
    *,
    seed: int = 20261211,
    time_levels: int = 4096,
    event_types: tuple[str, ...] = ("cause_a", "cause_b", "cause_c", "cause_d", "cause_e"),
    censor_rate: float = 0.12,
) -> list[tuple[int, Any]]:
    """Create a dense-time workload with several causes and censoring."""
    rng = random.Random(seed)
    labels = (*event_types, 0)
    weights = [1.0] * len(event_types) + [censor_rate * len(event_types)]
    records: list[tuple[int, Any]] = []
    append = records.append
    for _ in range(count):
        append((rng.randrange(1, time_levels + 1), rng.choices(labels, weights=weights, k=1)[0]))
    return records


def make_high_cardinality_records(
    count: int,
    *,
    seed: int = 20261212,
    type_count: int = 37,
    censor_every: int = 10,
) -> list[tuple[int, int]]:
    """Create nearly unique active times while keeping state sparse by cell."""
    records: list[tuple[int, int]] = []
    append = records.append
    base_time = 1_000_000
    for index in range(count):
        if index % censor_every == 0:
            append((base_time + index, 0))
        else:
            append((base_time + index, index % type_count + 1))
    return records


def benchmark_update(records: list[Any], *, rounds: int = 5) -> dict[str, Any]:
    """Measure ``CompetingRiskAccumulator.update`` over a prebuilt batch."""
    elapsed_rounds: list[float] = []
    state_metrics: dict[str, int] = {}

    # Warm up allocator and any one-time dictionary growth.
    warm = CompetingRiskAccumulator()
    warm.update(records)
    del warm
    gc.collect()

    for _ in range(rounds):
        accumulator = CompetingRiskAccumulator()
        started = time.perf_counter()
        accumulator.update(records)
        elapsed = time.perf_counter() - started
        elapsed_rounds.append(elapsed)
        state_metrics = {
            "time_cell_count": accumulator.time_count,
            "type_count": accumulator.type_count,
            "state_bytes_estimate": accumulator.state_bytes(),
        }
        del accumulator
        gc.collect()

    count = len(records)
    best_elapsed = min(elapsed_rounds)
    median_elapsed = statistics.median(elapsed_rounds)
    best_rate = count / best_elapsed
    median_rate = count / median_elapsed
    return {
        "record_count": count,
        "rounds": rounds,
        "elapsed_seconds_each": elapsed_rounds,
        "best_elapsed_seconds": best_elapsed,
        "median_elapsed_seconds": median_elapsed,
        "best_records_per_second": best_rate,
        "median_records_per_second": median_rate,
        **state_metrics,
        "threshold_records_per_second": 1_500_000,
        "passed_best_gate": best_rate >= 1_500_000,
        "passed_median_gate": median_rate >= 1_500_000,
    }


def run_standard_benchmarks(
    *, mixed_count: int = 3_000_000, high_cardinality_count: int = 1_500_000
) -> dict[str, Any]:
    mixed_records = make_mixed_records(mixed_count)
    mixed = benchmark_update(mixed_records, rounds=5)

    high_records = make_high_cardinality_records(high_cardinality_count)
    high = benchmark_update(high_records, rounds=3)

    return {
        "ok": bool(
            mixed["passed_best_gate"]
            and high["passed_best_gate"]
            and mixed["passed_median_gate"]
            and high["passed_median_gate"]
        ),
        "mixed_dense_times": mixed,
        "high_cardinality": high,
    }
