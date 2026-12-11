#!/usr/bin/env python3
"""Compare the C++ batch kernel with the pure-Python Horner reference path."""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import random
import statistics
import sys
import time
from array import array
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

import scalar_batch as sb  # noqa: E402
from scalar_batch.reference import evaluate_polynomial_python  # noqa: E402


def make_workload(point_count: int, degree: int, seed: int):
    rng = random.Random(seed)
    coefficients = [rng.uniform(-0.2, 0.2) for _ in range(degree + 1)]
    points = [rng.uniform(-1.0, 1.0) for _ in range(point_count)]
    return coefficients, points


def time_cpp(lib, coefficient_array, point_array, output_array,
             order_code: int, repeats: int) -> list[float]:
    pointer = sb.double_pointer
    call = lib.scalar_batch_evaluate_f64
    call(pointer(coefficient_array), len(coefficient_array), order_code,
         pointer(point_array), len(point_array), pointer(output_array), None)

    times = []
    for _ in range(repeats):
        started = time.perf_counter()
        rc = call(pointer(coefficient_array), len(coefficient_array),
                  order_code, pointer(point_array), len(point_array),
                  pointer(output_array), None)
        elapsed = time.perf_counter() - started
        if rc != 0:
            raise RuntimeError(f"C++ call failed with rc={rc}")
        times.append(elapsed)
    return times


def time_python_reference(coefficients: list[float],
                          points: list[float],
                          repeats: int) -> tuple[list[float], array]:
    reference = evaluate_polynomial_python(coefficients, points)
    times = []
    last_output = reference
    for _ in range(repeats):
        started = time.perf_counter()
        last_output = evaluate_polynomial_python(coefficients, points)
        times.append(time.perf_counter() - started)
    return times, last_output


def time_cpp_binding(lib, coefficients: list[float], points: list[float],
                     repeats: int) -> tuple[list[float], array]:
    sb.evaluate_polynomial(
        coefficients, points, order=sb.ORDER_ASCENDING, native_library=lib
    )
    times = []
    last_output = None
    for _ in range(repeats):
        started = time.perf_counter()
        last_output = sb.evaluate_polynomial(
            coefficients, points, order=sb.ORDER_ASCENDING,
            native_library=lib,
        )
        times.append(time.perf_counter() - started)
    return times, last_output


def max_abs_difference(left: array, right: array) -> float:
    worst = 0.0
    for a, b in zip(left, right):
        difference = abs(a - b)
        if difference > worst:
            worst = difference
    return worst


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--points", type=int, default=300_000)
    parser.add_argument("--degree", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--seed", type=int, default=50059)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "reports" / "benchmark-report.json")
    args = parser.parse_args()

    if args.points <= 0 or args.degree < 0 or args.repeats < 1:
        raise ValueError("invalid benchmark dimensions")

    library_path = ROOT / "build" / "libscalar_batch.so"
    if not library_path.exists():
        subprocess_run = __import__("subprocess").run
        built = subprocess_run(["make", "-C", str(ROOT), "lib"],
                              capture_output=True, text=True, check=False)
        if built.returncode != 0:
            print(built.stderr, file=sys.stderr)
            return 2

    lib = sb.load_library(library_path)
    coefficients, points = make_workload(args.points, args.degree, args.seed)
    coefficient_array = array("d", coefficients)
    point_array = array("d", points)
    output_array = array("d", [0.0]) * args.points

    cpp_times = time_cpp(lib, coefficient_array, point_array, output_array,
                         sb.ORDER_ASCENDING, args.repeats)
    binding_times, binding_output = time_cpp_binding(
        lib, coefficients, points, args.repeats
    )
    python_times, python_output = time_python_reference(
        coefficients, points, args.repeats
    )

    correctness_error = max_abs_difference(output_array, python_output)
    binding_error = max_abs_difference(binding_output, python_output)

    cpp_median = statistics.median(cpp_times)
    binding_median = statistics.median(binding_times)
    python_median = statistics.median(python_times)
    cpp_best = min(cpp_times)
    binding_best = min(binding_times)
    python_best = min(python_times)
    speedup_median = python_median / cpp_median
    speedup_best = python_best / cpp_best
    binding_speedup_median = python_median / binding_median
    binding_speedup_best = python_best / binding_best

    # A small checksum keeps the final C++ result observable to the optimizer.
    checksum = math.fsum(output_array[:: max(1, args.points // 1000)])

    passed = (
        speedup_median >= 8.0
        and binding_speedup_median >= 8.0
        and correctness_error < 1e-10
        and binding_error < 1e-10
    )
    report = {
        "uid": "5-0059",
        "gate": {
            "required_speedup_vs_python_reference": 8.0,
            "measured_speedup_median": speedup_median,
            "measured_speedup_best": speedup_best,
            "measured_binding_speedup_median": binding_speedup_median,
            "measured_binding_speedup_best": binding_speedup_best,
            "max_abs_error_vs_python_reference": correctness_error,
            "max_abs_error_binding_vs_python_reference": binding_error,
            "error_threshold": 1e-10,
            "passed": passed,
        },
        "workload": {
            "points": args.points,
            "degree": args.degree,
            "coefficient_count": args.degree + 1,
            "repeats": args.repeats,
            "seed": args.seed,
            "order": "ascending",
        },
        "timing_seconds": {
            "cpp_median": cpp_median,
            "cpp_best": cpp_best,
            "cpp_runs": cpp_times,
            "cpp_binding_median": binding_median,
            "cpp_binding_best": binding_best,
            "cpp_binding_runs": binding_times,
            "python_reference_median": python_median,
            "python_reference_best": python_best,
            "python_reference_runs": python_times,
        },
        "throughput_points_per_second": {
            "cpp_median": args.points / cpp_median,
            "cpp_binding_median": args.points / binding_median,
            "python_reference_median": args.points / python_median,
        },
        "checksum_sample": checksum,
        "environment": {
            "python": sys.version.split()[0],
            "platform": sys.platform,
            "cpu_count": os.cpu_count(),
            "load_average": os.getloadavg(),
            "library": str(library_path),
        },
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print(f"C++ median {cpp_median*1000:.3f} ms "
          f"({args.points / cpp_median:,.0f} points/s)")
    print(f"Python reference median {python_median*1000:.3f} ms "
          f"({args.points / python_median:,.0f} points/s)")
    print(f"speedup median={speedup_median:.2f}x best={speedup_best:.2f}x "
          f"max_error={correctness_error:.3e}")
    print(f"end-to-end binding speedup median={binding_speedup_median:.2f}x "
          f"best={binding_speedup_best:.2f}x binding_error={binding_error:.3e}")
    print(f"report={args.output}")
    if not passed:
        print("BENCHMARK GATE FAILED", file=sys.stderr)
        return 1
    print("BENCHMARK GATE PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
