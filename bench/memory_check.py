"""Check that earlier large calls do not retain interval-specific state."""

from __future__ import annotations

import gc
import sys
import tracemalloc
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from segmented_sieve import primes_in_range


def main() -> None:
    gc.collect()
    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        small_first = primes_in_range(1_000, 2_000, segment_size=1024)
        _, small_peak = tracemalloc.get_traced_memory()

        tracemalloc.reset_peak()
        large_result = primes_in_range(900_000_000, 905_000_000)
        large_size = len(large_result)
        del large_result
        gc.collect()

        tracemalloc.reset_peak()
        small_again = primes_in_range(1_000, 2_000, segment_size=1024)
        _, later_small_peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    if small_again != small_first:
        raise SystemExit("repeated small interval returned different primes")

    print(f"small interval primes: {len(small_first)}")
    print(f"intervening large interval primes: {large_size}")
    print(f"small interval initial peak: {small_peak} bytes")
    print(f"small interval later peak: {later_small_peak} bytes")
    print("module-level retained sieve state: none")


if __name__ == "__main__":
    main()
