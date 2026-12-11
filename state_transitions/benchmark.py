"""Deterministic throughput and sparse-state benchmark."""

from __future__ import annotations

import random
import sys
import time
from statistics import median
from typing import Any

from .counter import TransitionCounter


def make_random_sequence(transitions: int, state_count: int, seed: int = 20261211) -> list[str]:
    """Create one sequence containing exactly ``transitions`` adjacency pairs."""

    rng = random.Random(seed)
    labels = [f"state_{index:05d}" for index in range(state_count)]
    return [labels[rng.randrange(state_count)] for _ in range(transitions + 1)]


def make_mapped_shards(
    transitions: int, state_count: int, shard_count: int = 4, seed: int = 20261212
) -> tuple[list[list[str]], dict[str, str]]:
    rng = random.Random(seed)
    raw_labels = [f"raw_{index:05d}" for index in range(state_count)]
    mapping = {raw: f"canonical_{index:05d}" for index, raw in enumerate(raw_labels)}
    per_shard = transitions // shard_count
    shards: list[list[str]] = []
    for shard_index in range(shard_count):
        size = per_shard + (transitions - per_shard * shard_count if shard_index == 0 else 0)
        shards.append([raw_labels[rng.randrange(state_count)] for _ in range(size + 1)])
    return shards, mapping


def _rough_state_bytes(counter: TransitionCounter) -> int:
    edge_table = sys.getsizeof(counter._edges)
    edge_entries = sum(
        sys.getsizeof(key) + sys.getsizeof(value) for key, value in counter._edges.items()
    )
    labels = sum(sys.getsizeof(label) for label in counter._labels)
    arrays = (
        sum(sys.getsizeof(value) for value in counter._out_totals)
        + sum(sys.getsizeof(value) for value in counter._in_totals)
        + sum(sys.getsizeof(value) for value in counter._occurrences)
    )
    return edge_table + edge_entries + labels + arrays


def benchmark_sequence(
    sequence: list[str],
    *,
    rounds: int = 5,
    confidence_level: float = 0.95,
    min_row_support: int = 30,
) -> dict[str, Any]:
    elapsed: list[float] = []
    edge_count = 0
    state_count = 0
    state_bytes = 0

    for _ in range(rounds):
        counter = TransitionCounter(
            confidence_level=confidence_level,
            min_row_support=min_row_support,
        )
        started = time.perf_counter()
        counter.add_sequence(sequence)
        elapsed_seconds = time.perf_counter() - started
        elapsed.append(elapsed_seconds)
        edge_count = counter.edge_count
        state_count = counter.state_count
        state_bytes = _rough_state_bytes(counter)

    transition_count = len(sequence) - 1
    rates = [transition_count / value for value in elapsed]
    return {
        "transition_count": transition_count,
        "rounds": rounds,
        "elapsed_seconds_each": elapsed,
        "best_elapsed_seconds": min(elapsed),
        "median_elapsed_seconds": median(elapsed),
        "best_transitions_per_second": max(rates),
        "median_transitions_per_second": median(rates),
        "distinct_edge_count": edge_count,
        "state_count": state_count,
        "rough_state_bytes": state_bytes,
    }


def run_benchmark(
    *,
    transitions: int = 1_500_000,
    state_count: int = 64,
    rounds: int = 5,
    threshold: int = 1_500_000,
) -> dict[str, Any]:
    dense_sequence = make_random_sequence(transitions, state_count)
    dense = benchmark_sequence(dense_sequence, rounds=rounds)
    dense["scenario"] = "dense_canonical_labels"
    dense["threshold_transitions_per_second"] = threshold
    dense["passed_median_gate"] = dense["median_transitions_per_second"] >= threshold
    dense["passed_best_gate"] = dense["best_transitions_per_second"] >= threshold

    shards, mapping = make_mapped_shards(transitions, state_count)
    mapped_elapsed: list[float] = []
    mapped_edges = 0
    mapped_states = 0
    for _ in range(rounds):
        counter = TransitionCounter()
        started = time.perf_counter()
        for shard in shards:
            counter.add_sequence(shard, mapping=mapping)
        mapped_elapsed.append(time.perf_counter() - started)
        mapped_edges = counter.edge_count
        mapped_states = counter.state_count
    mapped_rates = [transitions / value for value in mapped_elapsed]
    mapped = {
        "scenario": "shard_local_renamed_labels",
        "transition_count": transitions,
        "rounds": rounds,
        "elapsed_seconds_each": mapped_elapsed,
        "best_elapsed_seconds": min(mapped_elapsed),
        "median_elapsed_seconds": median(mapped_elapsed),
        "best_transitions_per_second": max(mapped_rates),
        "median_transitions_per_second": median(mapped_rates),
        "distinct_edge_count": mapped_edges,
        "state_count": mapped_states,
        "threshold_transitions_per_second": threshold,
        "passed_median_gate": median(mapped_rates) >= threshold,
        "passed_best_gate": max(mapped_rates) >= threshold,
    }

    sparse_sequence = make_random_sequence(transitions, 512, seed=20261213)
    sparse = benchmark_sequence(sparse_sequence, rounds=max(3, rounds - 2))
    sparse["scenario"] = "sparse_real_state_pairs"
    sparse["threshold_transitions_per_second"] = threshold
    sparse["passed_median_gate"] = sparse["median_transitions_per_second"] >= threshold
    sparse["passed_best_gate"] = sparse["best_transitions_per_second"] >= threshold

    scenarios = [dense, mapped, sparse]
    return {
        "python": sys.version.split()[0],
        "platform": sys.platform,
        "threshold_transitions_per_second": threshold,
        "scenarios": scenarios,
        "passed": all(scenario["passed_median_gate"] for scenario in scenarios[:2]),
        "minimum_median_rate": min(scenario["median_transitions_per_second"] for scenario in scenarios),
    }
