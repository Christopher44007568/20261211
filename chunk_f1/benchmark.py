"""Deterministic throughput and frontier-state benchmarks."""

from __future__ import annotations

import random
import time
from statistics import median
from typing import Any

from .aggregator import ChunkF1Aggregator


LABEL_TYPES = ("PER", "LOC", "ORG", "MISC")


def generate_label_workload(
    tokens: int = 1_000_000,
    *,
    seed: int = 20261211,
    error_rate: float = 0.08,
    entity_probability: float = 0.68,
) -> tuple[list[str], list[str]]:
    """Generate paired BIO labels with long entities and controlled errors.

    Generation is deliberately outside timed aggregation measurements.
    Label strings are drawn from a small vocabulary and reused by slices.
    """

    rng = random.Random(seed)
    gold: list[str] = []
    predicted: list[str] = []

    while len(gold) < tokens:
        if rng.random() < entity_probability:
            length = rng.randint(1, 8)
            length = min(length, tokens - len(gold))
            entity_type = rng.choice(LABEL_TYPES)
            entity = [f"B-{entity_type}"] + [f"I-{entity_type}"] * (length - 1)
            gold.extend(entity)

            if rng.random() < error_rate:
                error_kind = rng.randrange(3)
                if error_kind == 0:
                    wrong_type = rng.choice([item for item in LABEL_TYPES if item != entity_type])
                    predicted_entity = [f"B-{wrong_type}"] + [f"I-{wrong_type}"] * (length - 1)
                elif error_kind == 1 and length > 1:
                    predicted_entity = [f"B-{entity_type}"] + ["O"] + [f"I-{entity_type}"] * (length - 2)
                else:
                    predicted_entity = entity[:-1] + ["O"]
            else:
                predicted_entity = entity
            predicted.extend(predicted_entity)
        else:
            gold.append("O")
            if rng.random() < error_rate:
                predicted.append(rng.choice(("B-PER", "I-LOC", "B-ORG", "I-MISC")))
            else:
                predicted.append("O")

    if len(gold) > tokens:
        gold = gold[:tokens]
        predicted = predicted[:tokens]
    return gold, predicted


def build_chunks(
    gold: list[str],
    predicted: list[str],
    chunk_size: int,
    *,
    sequence_id: str = "benchmark",
) -> list[dict[str, Any]]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    chunks: list[dict[str, Any]] = []
    for start in range(0, len(gold), chunk_size):
        end = min(start + chunk_size, len(gold))
        chunks.append(
            {
                "sequence_id": sequence_id,
                "start": start,
                "gold_labels": gold[start:end],
                "pred_labels": predicted[start:end],
            }
        )
    return chunks

def run_throughput_benchmark(
    *,
    tokens: int = 1_000_000,
    chunk_size: int = 1024,
    repeats: int = 5,
    seed: int = 20261211,
    min_rate: float = 1_000_000.0,
) -> dict[str, Any]:
    gold, predicted = generate_label_workload(tokens, seed=seed)
    chunks = build_chunks(gold, predicted, chunk_size)
    rates: list[float] = []
    elapsed_values: list[float] = []
    final_report: dict[str, Any] | None = None
    state_high_water = {
        "unfinished_sequences": 0,
        "open_gold_entities": 0,
        "open_predicted_entities": 0,
        "boundary_entities": 0,
        "parser_frontier_slots": 0,
    }

    for _ in range(repeats):
        aggregator = ChunkF1Aggregator()
        started = time.perf_counter()
        for chunk in chunks:
            aggregator.add_chunk(chunk)
            snapshot = aggregator.state_snapshot()
            for key in state_high_water:
                state_high_water[key] = max(state_high_water[key], snapshot[key])
        elapsed = time.perf_counter() - started
        report = aggregator.finish()
        elapsed_values.append(elapsed)
        rates.append(tokens / elapsed)
        final_report = report.to_dict()

    median_rate = median(rates)
    return {
        "tokens": tokens,
        "chunk_size": chunk_size,
        "repeats": repeats,
        "elapsed_seconds": elapsed_values,
        "tokens_per_second": rates,
        "median_tokens_per_second": median_rate,
        "min_tokens_per_second": min(rates),
        "max_tokens_per_second": max(rates),
        "gate_min_tokens_per_second": min_rate,
        "gate_passed": median_rate >= min_rate,
        "state_high_water": state_high_water,
        "final_report": final_report,
    }


def run_state_scaling_probe(active_sequences: int = 5000) -> dict[str, Any]:
    """Feed one boundary-crossing entity fragment per interleaved sequence.

    Each sequence supplies the first two BIO tokens of a multi-token entity.
    The aggregator must retain one gold and one prediction frontier per
    unfinished sequence rather than storing all completed entities.
    """

    aggregator = ChunkF1Aggregator()
    for index in range(active_sequences):
        sequence_id = f"seq-{index:06d}"
        fragment = ["B-PER", "I-PER"]
        aggregator.add(fragment, fragment, sequence_id=sequence_id, start=0)

    snapshot = aggregator.state_snapshot()
    # The workload has one logical cross-boundary entity per sequence on each
    # annotation side.  The retained frontier records are therefore exactly
    # two per active logical sequence, while sequence metadata is O(sequences).
    expected_open = active_sequences * 2
    structural_budget = 2 * active_sequences
    return {
        "active_sequences": active_sequences,
        "snapshot": snapshot,
        "expected_open_frontiers": expected_open,
        "frontier_records_within_twice_active_sequences": snapshot["parser_frontier_slots"]
        <= structural_budget,
        "boundary_records_within_twice_active_sequences": snapshot["boundary_entities"]
        <= structural_budget,
    }


def benchmark_report(
    *,
    tokens: int = 1_000_000,
    chunk_sizes: tuple[int, ...] = (4096, 1024, 256),
    repeats: int = 3,
) -> dict[str, Any]:
    return {
        "throughput": [
            run_throughput_benchmark(
                tokens=tokens,
                chunk_size=chunk_size,
                repeats=repeats,
            )
            for chunk_size in chunk_sizes
        ],
        "state_scaling": run_state_scaling_probe(),
    }
