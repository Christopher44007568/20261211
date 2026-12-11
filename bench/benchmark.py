#!/usr/bin/env python3
"""Same-buffer benchmark for the native FFT kernel and naive DFT.

Both implementations are the C++ ABI in ``cpp/fft_batch.cpp`` and operate on
the same interleaved complex128 buffers.  The naive path is the deliberately
straight O(B*N^2) reference, not a Python loop with different runtime costs.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import platform
import random
import sys
import time
from array import array
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from complex_fft_batch._native import check_status, lib, version  # noqa: E402

SPEED_GATE = 20.0

CASES = [
    {"name": "power2-batch-64x1024", "batch": 64, "n": 1024},
    {"name": "nonpower-batch-32x1000", "batch": 32, "n": 1000},
    {"name": "power2-batch-16x2048", "batch": 16, "n": 2048},
    {"name": "tail-nonpower-batch-4x1023", "batch": 4, "n": 1023},
    {"name": "power2-batch-8x4096", "batch": 8, "n": 4096},
]


def double_pointer(buffer: array) -> ctypes.POINTER(ctypes.c_double):
    return ctypes.cast(buffer.buffer_info()[0], ctypes.POINTER(ctypes.c_double))


def make_input(batch: int, n: int, seed: int) -> array:
    total_doubles = 2 * batch * n
    data = array("d", [0.0]) * total_doubles
    rng = random.Random(seed)
    for index in range(0, total_doubles, 2):
        data[index] = rng.uniform(-1.0, 1.0)
        data[index + 1] = rng.uniform(-1.0, 1.0)
    return data


def best_time(callback, repeats: int) -> tuple[float, list[float]]:
    timings = []
    for _ in range(repeats):
        started = time.perf_counter()
        callback()
        timings.append(time.perf_counter() - started)
    return min(timings), timings


def run_case(case: dict, fft_repeats: int, naive_repeats: int) -> dict:
    batch = case["batch"]
    n = case["n"]
    total_doubles = 2 * batch * n
    source = make_input(batch, n, seed=1000 + n + batch)
    fft_output = array("d", [0.0]) * total_doubles
    naive_output = array("d", [0.0]) * total_doubles

    source_pointer = double_pointer(source)
    fft_pointer = double_pointer(fft_output)
    naive_pointer = double_pointer(naive_output)

    check_status(
        lib.cfb_transform_batch(source_pointer, fft_pointer, batch, n, -1, None)
    )
    check_status(
        lib.cfb_naive_batch(source_pointer, naive_pointer, batch, n, -1)
    )

    max_difference = max(
        abs(fft_output[i] - naive_output[i]) for i in range(total_doubles)
    )

    fft_best, fft_times = best_time(
        lambda: check_status(
            lib.cfb_transform_batch(source_pointer, fft_pointer, batch, n, -1, None)
        ),
        fft_repeats,
    )
    naive_best, naive_times = best_time(
        lambda: check_status(
            lib.cfb_naive_batch(source_pointer, naive_pointer, batch, n, -1)
        ),
        naive_repeats,
    )

    speedup = naive_best / fft_best
    return {
        "name": case["name"],
        "batch": batch,
        "n": n,
        "complex_samples": batch * n,
        "complex_array_bytes": batch * n * 16,
        "fft_best_seconds": fft_best,
        "naive_best_seconds": naive_best,
        "fft_times_seconds": fft_times,
        "naive_times_seconds": naive_times,
        "speedup": speedup,
        "gate": SPEED_GATE,
        "passed": speedup >= SPEED_GATE and max_difference < 1.0e-6,
        "max_abs_output_difference_vs_native_naive": max_difference,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts" / "benchmark.json")
    parser.add_argument("--quick", action="store_true", help="use fewer timing repeats")
    args = parser.parse_args()

    fft_repeats = 3 if args.quick else 7
    naive_repeats = 1 if args.quick else 3
    results = [run_case(case, fft_repeats, naive_repeats) for case in CASES]

    report = {
        "kernel_version": version(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_count": __import__("os").cpu_count(),
        "gate_speedup": SPEED_GATE,
        "same_buffer_same_language_baseline": True,
        "cases": results,
        "all_passed": all(item["passed"] for item in results),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")

    print(f"{'case':32s} {'FFT ms':>12s} {'naive ms':>12s} {'speedup':>10s} {'gate':>6s}")
    for item in results:
        print(
            f"{item['name']:32s} "
            f"{item['fft_best_seconds'] * 1000:12.4f} "
            f"{item['naive_best_seconds'] * 1000:12.4f} "
            f"{item['speedup']:10.2f}x "
            f"{item['gate']:5.1f}x "
            f"{'PASS' if item['passed'] else 'FAIL'}"
        )
    print(f"report: {args.output}")
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
