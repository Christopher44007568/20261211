"""Throughput and state-growth checks for the streaming accumulator."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

from .accumulator import EqualOpportunityAccumulator


def make_records(count: int, group_count: int, seed: int = 20261211) -> list[tuple[int, int, int]]:
    rng = random.Random(seed)
    return [
        (
            rng.randrange(group_count),
            rng.randrange(2),
            rng.randrange(2),
        )
        for _ in range(count)
    ]


def median(values: list[float]) -> float:
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2


def run_throughput(count: int = 2_000_000, group_count: int = 20, repeats: int = 3) -> dict:
    rows = make_records(count, group_count)
    rates = []
    elapsed_seconds = []

    for _ in range(repeats):
        calculator = EqualOpportunityAccumulator()
        start = time.perf_counter()
        calculator.update(rows)
        elapsed = time.perf_counter() - start
        elapsed_seconds.append(elapsed)
        rates.append(count / elapsed)

    return {
        "records": count,
        "group_count": group_count,
        "repeats": repeats,
        "elapsed_seconds": elapsed_seconds,
        "records_per_second": rates,
        "median_records_per_second": median(rates),
        "minimum_records_per_second": min(rates),
        "threshold_records_per_second": 2_000_000,
        "passed": min(rates) >= 2_000_000,
    }


def run_state_growth() -> dict:
    small = EqualOpportunityAccumulator()
    small.update(make_records(10_000, group_count=10, seed=11))
    large = EqualOpportunityAccumulator()
    large.update(make_records(100_000, group_count=100, seed=12))

    return {
        "small_group_count": small.group_count,
        "large_group_count": large.group_count,
        "small_state_bytes": small.state_bytes(),
        "large_state_bytes": large.state_bytes(),
        "large_to_small_group_ratio": large.group_count / small.group_count,
        "large_to_small_state_ratio": large.state_bytes() / small.state_bytes(),
        "passed": large.group_count == 100 and large.record_count == 100_000,
    }


def run_shard_benchmark(count: int = 2_000_000, shard_size: int = 50_000) -> dict:
    rows = make_records(count, group_count=20, seed=13)
    shards = [rows[index:index + shard_size] for index in range(0, count, shard_size)]
    random.Random(14).shuffle(shards)

    start = time.perf_counter()
    total = EqualOpportunityAccumulator()
    for shard in shards:
        total.update(shard)
    elapsed = time.perf_counter() - start

    direct = EqualOpportunityAccumulator().update(rows)
    return {
        "records": count,
        "shards": len(shards),
        "elapsed_seconds": elapsed,
        "records_per_second": count / elapsed,
        "counts_match_single_batch": total.counts == direct.counts,
        "passed": count / elapsed >= 2_000_000 and total.counts == direct.counts,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", type=int, default=2_000_000)
    parser.add_argument("--groups", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, default=Path("artifacts/benchmark-report.json"))
    args = parser.parse_args()

    report = {
        "throughput": run_throughput(args.records, args.groups, args.repeats),
        "sharded_throughput": run_shard_benchmark(args.records),
        "state_growth": run_state_growth(),
    }
    report["all_passed"] = all(
        section["passed"]
        for section in (report["throughput"], report["sharded_throughput"], report["state_growth"])
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
