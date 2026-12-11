"""Deterministic throughput and state-growth benchmark."""

from __future__ import annotations

import argparse
import json
import resource
import statistics
import time
from pathlib import Path
from typing import Any, Iterator

from .aggregator import build_report
from .model import EvaluatorConfig
from .pipeline import ingest_records


def _mix(index: int, seed: int) -> int:
    value = (index + 1) * 2654435761 + seed * 2246822519
    return value & 0xFFFFFFFF


def make_benchmark_record(index: int, models: int, seed: int = 20261211) -> tuple[Any, ...]:
    """Create one deterministic compact comparison without random state."""
    mix = _mix(index, seed)
    first = mix % models
    second = (mix >> 8) % models
    if second == first:
        second = (second + 1) % models

    first_id = first
    second_id = second
    low_id, high_id = sorted((first_id, second_id))
    low_is_left = ((mix >> 16) & 1) == 0
    left_id = low_id if low_is_left else high_id
    right_id = high_id if low_is_left else low_id

    bucket = (mix >> 24) % 100
    if bucket < 12:
        outcome: str | int = "tie"
    elif ((mix >> 20) & 1) == 0:
        outcome = low_id
    else:
        outcome = high_id

    # Compact supported schema: (vote_id, left_model, right_model, outcome).
    return (index, left_id, right_id, outcome)


def benchmark_records(
    records: int = 2_000_000,
    models: int = 64,
    duplicate_ratio: float = 0.10,
    seed: int = 20261211,
) -> Iterator[tuple[Any, ...]]:
    unique_count = int(records * (1.0 - duplicate_ratio))
    for index in range(unique_count):
        yield make_benchmark_record(index, models, seed)

    duplicate_count = records - unique_count
    for offset in range(duplicate_count):
        source_index = offset % max(1, unique_count)
        yield make_benchmark_record(source_index, models, seed)


def run_benchmark(
    records: int = 2_000_000,
    models: int = 64,
    duplicate_ratio: float = 0.10,
    repeats: int = 5,
    target_rate: int = 2_000_000,
    seed: int = 20261211,
) -> dict[str, Any]:
    if records <= 0 or repeats <= 0:
        raise ValueError("records and repeats must be positive")
    if not 0.0 <= duplicate_ratio < 1.0:
        raise ValueError("duplicate_ratio must be in [0, 1)")

    config = EvaluatorConfig(confidence=0.95)
    rates: list[float] = []
    end_to_end_rates: list[float] = []
    report_build_seconds: list[float] = []
    pair_counts: list[int] = []
    duplicate_counts: list[int] = []

    # Materialize the deterministic workload before timing. The measured phase
    # is comparison ingestion, not record generation or report finalization.
    workload = list(benchmark_records(records, models, duplicate_ratio, seed))

    # One warm-up pass keeps allocator and cache behavior out of the median.
    warm = ingest_records(workload, config)
    build_report(warm.accumulator, warm.diagnostics, config)
    warm_pair_count = warm.accumulator.active_pair_count
    warm_duplicates = warm.diagnostics.duplicate_votes

    for _ in range(repeats):
        started = time.perf_counter()
        ingested = ingest_records(workload, config)
        ingest_elapsed = time.perf_counter() - started

        report_started = time.perf_counter()
        build_report(ingested.accumulator, ingested.diagnostics, config)
        report_elapsed = time.perf_counter() - report_started

        rates.append(records / ingest_elapsed)
        end_to_end_rates.append(records / (ingest_elapsed + report_elapsed))
        report_build_seconds.append(report_elapsed)
        pair_counts.append(ingested.accumulator.active_pair_count)
        duplicate_counts.append(ingested.diagnostics.duplicate_votes)

    median_rate = statistics.median(rates)
    median_end_to_end_rate = statistics.median(end_to_end_rates)
    peak_rss_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    expected_max_pairs = models * (models - 1) // 2
    return {
        "tool": "pair_preference.benchmark",
        "records_per_run": records,
        "unique_records_per_run": int(records * (1.0 - duplicate_ratio)),
        "duplicate_records_per_run": records - int(records * (1.0 - duplicate_ratio)),
        "models": models,
        "repeats": repeats,
        "ingest_rates_per_second": [round(rate, 3) for rate in rates],
        "median_rate_per_second": round(median_rate, 3),
        "median_ingest_rate_per_second": round(median_rate, 3),
        "end_to_end_rates_per_second": [round(rate, 3) for rate in end_to_end_rates],
        "median_end_to_end_rate_per_second": round(median_end_to_end_rate, 3),
        "median_report_build_seconds": round(statistics.median(report_build_seconds), 6),
        "minimum_rate_per_second": round(min(rates), 3),
        "maximum_rate_per_second": round(max(rates), 3),
        "target_rate_per_second": target_rate,
        "passed": median_rate >= target_rate,
        "end_to_end_passed": median_end_to_end_rate >= target_rate,
        "active_pair_counts": pair_counts,
        "warm_active_pair_count": warm_pair_count,
        "expected_max_pairs": expected_max_pairs,
        "pair_state_within_model_space": all(count <= expected_max_pairs for count in pair_counts),
        "duplicate_votes": duplicate_counts[-1],
        "warm_duplicate_votes": warm_duplicates,
        "peak_rss_mib": round(peak_rss_kib / 1024.0, 2),
        "seed": seed,
        "workload_records_materialized": len(workload),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Benchmark pairwise preference ingestion")
    parser.add_argument("--records", type=int, default=2_000_000)
    parser.add_argument("--models", type=int, default=64)
    parser.add_argument("--duplicate-ratio", type=float, default=0.10)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--target", type=int, default=2_000_000)
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument("--output", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = run_benchmark(
        records=args.records,
        models=args.models,
        duplicate_ratio=args.duplicate_ratio,
        repeats=args.repeats,
        target_rate=args.target,
        seed=args.seed,
    )
    text = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
