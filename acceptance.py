#!/usr/bin/env python3
"""End-to-end acceptance checks for the segmented prime sieve."""

from __future__ import annotations

import gc
import json
import re
import subprocess
import sys
import time
import tracemalloc
from datetime import datetime, timezone
from math import isqrt
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from segmented_sieve import primes_in_range  # noqa: E402

SPEED_GATE = 8.0
MEMORY_RATIO_GATE = 1.2
BENCHMARK_LOW = 900_000_000
BENCHMARK_HIGH = 905_000_000
REPEATS = 3


def naive_primes_in_range(low: int, high: int) -> list[int]:
    if high < 2 or low > high:
        return []
    composite = bytearray(high + 1)
    composite[0] = composite[1] = 1
    for value in range(2, isqrt(high) + 1):
        if not composite[value]:
            start = value * value
            composite[start::value] = b"\x01" * ((high - start) // value + 1)
    start = max(2, low)
    return [value for value in range(start, high + 1) if not composite[value]]


def make_record(name: str, passed: bool, detail: str, metrics: dict | None = None) -> dict:
    record = {
        "name": name,
        "passed": bool(passed),
        "detail": detail,
        "metrics": metrics or {},
    }
    print(f"[{'PASS' if passed else 'FAIL'}] {name}: {detail}", flush=True)
    return record


def run_unit_tests() -> tuple[dict, bool]:
    started = time.perf_counter()
    process = subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    elapsed = time.perf_counter() - started
    output = process.stdout or ""
    tail = "\n".join(output.splitlines()[-25:])
    print(tail, flush=True)
    match = re.search(r"^Ran\s+(\d+)\s+tests?", output, flags=re.MULTILINE)
    return (
        {
            "returncode": process.returncode,
            "elapsed_seconds": elapsed,
            "test_count": int(match.group(1)) if match else None,
            "output_tail": tail,
        },
        process.returncode == 0,
    )


def check_exact_parity() -> dict:
    expected = naive_primes_in_range(BENCHMARK_LOW, BENCHMARK_HIGH)
    actual = primes_in_range(BENCHMARK_LOW, BENCHMARK_HIGH)
    no_duplicates = len(actual) == len(set(actual))
    inclusive_endpoints = (
        primes_in_range(900_000_011, 900_000_011) == [900_000_011]
        and primes_in_range(900_000_041, 900_000_041) == [900_000_041]
    )
    passed = actual == expected and no_duplicates and inclusive_endpoints
    return make_record(
        "exact-reference-parity",
        passed,
        "output order, endpoint inclusion, duplicates and naive reference all agree",
        {
            "interval": [BENCHMARK_LOW, BENCHMARK_HIGH],
            "prime_count": len(actual),
            "unique_prime_count": len(set(actual)),
        },
    )


def measure_time(function, *args) -> tuple[list[int], float]:
    timings = []
    result = []
    for _ in range(REPEATS):
        begin = time.perf_counter()
        result = function(*args)
        timings.append(time.perf_counter() - begin)
    return result, min(timings)


def check_performance() -> dict:
    naive_result, naive_time = measure_time(
        naive_primes_in_range, BENCHMARK_LOW, BENCHMARK_HIGH
    )
    segmented_result, segmented_time = measure_time(
        primes_in_range, BENCHMARK_LOW, BENCHMARK_HIGH
    )
    speedup = naive_time / segmented_time
    passed = segmented_result == naive_result and speedup >= SPEED_GATE
    return make_record(
        "performance-gate",
        passed,
        f"best-of-{REPEATS} speedup is {speedup:.2f}x, gate is {SPEED_GATE:.1f}x",
        {
            "naive_best_seconds": naive_time,
            "segmented_best_seconds": segmented_time,
            "speedup": speedup,
            "gate": SPEED_GATE,
        },
    )


def measure_peak(function, *args) -> tuple[list[int], int]:
    gc.collect()
    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        result = function(*args)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return result, peak


def check_memory() -> dict:
    naive_result, naive_peak = measure_peak(
        naive_primes_in_range, BENCHMARK_LOW, BENCHMARK_HIGH
    )
    segmented_result, segmented_peak = measure_peak(
        primes_in_range, BENCHMARK_LOW, BENCHMARK_HIGH
    )
    ratio = segmented_peak / naive_peak
    passed = segmented_result == naive_result and ratio < MEMORY_RATIO_GATE
    return make_record(
        "resource-gate",
        passed,
        f"peak allocation ratio is {ratio:.4f}, gate is below {MEMORY_RATIO_GATE:.1f}",
        {
            "naive_peak_bytes": naive_peak,
            "segmented_peak_bytes": segmented_peak,
            "ratio": ratio,
            "gate": MEMORY_RATIO_GATE,
        },
    )


def check_statelessness() -> dict:
    first = primes_in_range(1_000, 2_000, segment_size=1024)
    large = primes_in_range(BENCHMARK_LOW, BENCHMARK_HIGH)
    del large
    gc.collect()
    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        later = primes_in_range(1_000, 2_000, segment_size=1024)
        _, later_peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    passed = later == first and later_peak < 100_000
    return make_record(
        "stateless-repeated-calls",
        passed,
        "a preceding 5,000,001-number interval does not enlarge the next small call",
        {
            "small_interval_prime_count": len(first),
            "later_small_peak_bytes": later_peak,
        },
    )


def main() -> int:
    unit_metrics, unit_passed = run_unit_tests()
    records = [
        make_record("unit-tests", unit_passed, "unittest discovery completed", unit_metrics),
        check_exact_parity(),
        check_performance(),
        check_memory(),
        check_statelessness(),
    ]
    all_passed = all(record["passed"] for record in records)
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "all_passed": all_passed,
        "records": records,
    }
    artifacts = ROOT / "artifacts"
    artifacts.mkdir(exist_ok=True)
    report_path = artifacts / "acceptance_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(f"report: {report_path}", flush=True)
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
