"""Deterministic throughput and state-growth benchmarks."""

from __future__ import annotations

import argparse
import json
import random
import resource
import statistics
import time
import tracemalloc
from pathlib import Path
from typing import Any

from .aggregator import RankingAggregator
from .core import RankingConfig


def generate_shards(
    n_candidates: int = 1_000_000,
    user_count: int = 20_000,
    shard_count: int = 8,
    seed: int = 20261211,
) -> tuple[list[list[dict[str, Any]]], dict[str, int]]:
    """Generate shuffled shards with ties, missing labels and graded relevance."""
    if n_candidates % user_count != 0:
        raise ValueError("n_candidates must be divisible by user_count for this workload")
    candidates_per_user = n_candidates // user_count
    rng = random.Random(seed)
    records: list[dict[str, Any]] = []

    for user_id in range(user_count):
        for candidate_index in range(candidates_per_user):
            # Quantized scores create many equal-score groups while retaining
            # a deterministic ranking distribution.
            score = round(rng.random() * 40.0) / 4.0
            roll = rng.random()
            if roll < 0.18:
                relevance: int | None = 1
            elif roll < 0.27:
                relevance = 2
            elif roll < 0.42:
                relevance = None
            else:
                relevance = 0
            records.append(
                {
                    "user_id": user_id,
                    "candidate_id": f"u{user_id:05d}-c{candidate_index:04d}",
                    "score": score,
                    "relevance": relevance,
                }
            )

    rng.shuffle(records)
    base, remainder = divmod(len(records), shard_count)
    shards: list[list[dict[str, Any]]] = []
    start = 0
    for shard_index in range(shard_count):
        size = base + (1 if shard_index < remainder else 0)
        end = start + size
        shards.append(records[start:end])
        start = end

    return shards, {
        "candidates": n_candidates,
        "users": user_count,
        "candidates_per_user": candidates_per_user,
        "shards": shard_count,
        "seed": seed,
    }


def run_benchmark(
    n_candidates: int = 1_000_000,
    user_count: int = 20_000,
    shard_count: int = 8,
    repeats: int = 3,
    gate_per_second: float = 1_000_000,
) -> dict[str, Any]:
    shards, generation = generate_shards(
        n_candidates=n_candidates,
        user_count=user_count,
        shard_count=shard_count,
    )
    config = RankingConfig()

    warmup = RankingAggregator(config)
    for shard in shards:
        warmup.add_many(shard)
    warm_report = warmup.finalize()

    end_to_end_seconds: list[float] = []
    ingestion_seconds: list[float] = []
    finalization_seconds: list[float] = []

    for _ in range(repeats):
        aggregator = RankingAggregator(config)
        start = time.perf_counter()
        for shard in shards:
            aggregator.add_many(shard)
        after_ingestion = time.perf_counter()
        report = aggregator.finalize()
        after_finalization = time.perf_counter()

        ingestion_seconds.append(after_ingestion - start)
        finalization_seconds.append(after_finalization - after_ingestion)
        end_to_end_seconds.append(after_finalization - start)

    end_to_end_rates = [n_candidates / seconds for seconds in end_to_end_seconds]
    ingestion_rates = [n_candidates / seconds for seconds in ingestion_seconds]
    median_end_to_end = statistics.median(end_to_end_rates)
    median_ingestion = statistics.median(ingestion_rates)

    return {
        "tool": "ranking_metrics.benchmark",
        "workload": generation,
        "repeats": repeats,
        "gate_candidates_per_second": gate_per_second,
        "end_to_end_seconds": end_to_end_seconds,
        "ingestion_seconds": ingestion_seconds,
        "finalization_seconds": finalization_seconds,
        "end_to_end_candidates_per_second": end_to_end_rates,
        "ingestion_candidates_per_second": ingestion_rates,
        "median_end_to_end_per_second": median_end_to_end,
        "median_ingestion_per_second": median_ingestion,
        "passed": median_end_to_end >= gate_per_second,
        "mean_ndcg": warm_report.mean_ndcg,
        "mean_hit_rate": warm_report.mean_hit_rate,
        "effective_user_count": warm_report.effective_user_count,
        "unique_candidates": warm_report.unique_candidates,
    }


def memory_check(
    n_candidates: int = 1_000_000,
    user_count: int = 20_000,
) -> dict[str, Any]:
    shards, generation = generate_shards(
        n_candidates=n_candidates,
        user_count=user_count,
        shard_count=8,
    )
    tracemalloc.start()
    aggregator = RankingAggregator(RankingConfig())
    for shard in shards:
        aggregator.add_many(shard)
    report = aggregator.finalize()
    _, peak_tracemalloc = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return {
        "workload": generation,
        "active_users": aggregator.user_count,
        "unique_candidates": aggregator.unique_candidate_count,
        "total_observations": aggregator.total_observations,
        "tracemalloc_peak_bytes": peak_tracemalloc,
        "tracemalloc_peak_mib": peak_tracemalloc / (1024 * 1024),
        "process_max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "state_grows_only_with_active_users": (
            aggregator.user_count == user_count
            and aggregator.unique_candidate_count == n_candidates
        ),
        "mean_ndcg": report.mean_ndcg,
        "mean_hit_rate": report.mean_hit_rate,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=int, default=1_000_000)
    parser.add_argument("--users", type=int, default=20_000)
    parser.add_argument("--shards", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)

    report = run_benchmark(
        n_candidates=args.candidates,
        user_count=args.users,
        shard_count=args.shards,
        repeats=args.repeats,
    )
    text = json.dumps(report, ensure_ascii=False, indent=2)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    return 0 if report["passed"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
