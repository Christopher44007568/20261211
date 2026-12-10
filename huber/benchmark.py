"""End-to-end throughput benchmark for the public Python API."""

from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from pathlib import Path

from .api import fit_shards


def generate_records(records: int, seed: int = 20261211) -> tuple[list[float], list[float]]:
    rng = random.Random(seed)
    values: list[float] = []
    weights: list[float] = []
    for index in range(records):
        pattern = index % 20
        if pattern < 14:
            value = rng.gauss(0.0, 1.0)
        elif pattern < 17:
            value = round(rng.gauss(0.0, 1.0) * 4.0) / 4.0
        elif pattern == 17:
            value = 100.0 + index % 17
        elif pattern == 18:
            value = -80.0 - index % 13
        else:
            value = 500.0 * (rng.random() - 0.5)
        values.append(value)

        if index % 5 == 0:
            weight = 0.5
        elif index % 7 == 0:
            weight = 3.0
        elif index % 11 == 0:
            weight = 10.0
        else:
            weight = 1.0
        weights.append(weight)
    return values, weights


def split_shards(values: list[float], weights: list[float],
                 shard_count: int) -> list[tuple[list[float], list[float]]]:
    total = len(values)
    base, remainder = divmod(total, shard_count)
    shards = []
    start = 0
    for shard in range(shard_count):
        size = base + (1 if shard < remainder else 0)
        end = start + size
        shards.append((values[start:end], weights[start:end]))
        start = end
    return shards


def run_benchmark(records: int = 2_000_000, shard_count: int = 8,
                  repeats: int = 5, warmup: int = 1) -> dict[str, object]:
    values, weights = generate_records(records)
    shards = split_shards(values, weights, shard_count)

    warm_result = fit_shards(shards, tolerance=1e-14)
    rates: list[float] = []
    seconds: list[float] = []
    for _ in range(repeats):
        start = time.perf_counter()
        result = fit_shards(shards, tolerance=1e-14)
        elapsed = time.perf_counter() - start
        seconds.append(elapsed)
        rates.append(records / elapsed)

    median_rate = statistics.median(rates)
    return {
        "records": records,
        "shards": shard_count,
        "repeats": repeats,
        "warmup": warmup,
        "seconds": seconds,
        "records_per_second": rates,
        "median_records_per_second": median_rate,
        "gate_records_per_second": 2_000_000,
        "passed": median_rate >= 2_000_000,
        "location": warm_result.location,
        "scale": warm_result.scale,
        "iterations": warm_result.iterations,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=int, default=2_000_000)
    parser.add_argument("--shards", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)

    report = run_benchmark(args.records, args.shards, args.repeats)
    text = json.dumps(report, ensure_ascii=False, indent=2)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    return 0 if report["passed"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
