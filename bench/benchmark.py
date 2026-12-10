"""Performance and peak-memory comparison for the segmented sieve."""

from __future__ import annotations

import tracemalloc
import sys
from math import isqrt
from time import perf_counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from segmented_sieve import primes_in_range


def naive_primes_in_range(low: int, high: int) -> list[int]:
    """Reference Eratosthenes sieve that allocates the complete [0, high] range."""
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


def measure_time(callable_obj, *args, repeats: int):
    times = []
    result = None
    for _ in range(repeats):
        begin = perf_counter()
        result = callable_obj(*args)
        times.append(perf_counter() - begin)
    return result, min(times)


def measure_peak(callable_obj, *args):
    tracemalloc.start()
    try:
        result = callable_obj(*args)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return result, peak


def main() -> None:
    low = 900_000_000
    high = 905_000_000
    repeats = 3

    naive_result, naive_time = measure_time(
        naive_primes_in_range, low, high, repeats=repeats
    )
    segmented_result, segmented_time = measure_time(
        primes_in_range, low, high, repeats=repeats
    )
    naive_memory_result, naive_peak = measure_peak(naive_primes_in_range, low, high)
    segmented_memory_result, segmented_peak = measure_peak(primes_in_range, low, high)

    if segmented_result != naive_result:
        raise SystemExit("segmented sieve output does not match the exact reference")
    if segmented_memory_result != naive_memory_result:
        raise SystemExit("memory check received different reference output")

    speedup = naive_time / segmented_time
    memory_ratio = segmented_peak / naive_peak
    print(f"interval: [{low}, {high}]")
    print(f"prime count: {len(segmented_result)}")
    print(f"naive best time: {naive_time:.4f}s, peak Python allocation: {naive_peak} bytes")
    print(
        f"segmented best time: {segmented_time:.4f}s, "
        f"peak Python allocation: {segmented_peak} bytes"
    )
    print(f"speedup: {speedup:.2f}x")
    print(f"segmented/naive peak allocation ratio: {memory_ratio:.3f}")


if __name__ == "__main__":
    main()
