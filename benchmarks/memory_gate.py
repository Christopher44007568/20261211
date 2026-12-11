#!/usr/bin/env python3
"""Measure process RSS beyond the explicit input/output arrays."""

from __future__ import annotations

import argparse
import json
import math
import os
import resource
import sys
import time
from array import array
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

import scalar_batch as sb  # noqa: E402


def read_vm_rss_kib() -> int:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1])
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--points", type=int, default=8_000_000)
    parser.add_argument("--degree", type=int, default=32)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "reports" / "memory-report.json")
    args = parser.parse_args()

    library_path = ROOT / "build" / "libscalar_batch.so"
    if not library_path.exists():
        import subprocess
        built = subprocess.run(["make", "-C", str(ROOT), "lib"],
                               capture_output=True, text=True, check=False)
        if built.returncode != 0:
            print(built.stderr, file=sys.stderr)
            return 2

    lib = sb.load_library(library_path)
    point_count = args.points
    coefficients = array(
        "d",
        (0.05 * math.sin(i * 0.73) for i in range(args.degree + 1)),
    )
    # Preallocate exact-size arrays so the measurement does not include
    # temporary reallocation copies from a growing array constructor.
    points = array("d", [0.0]) * point_count
    for index in range(point_count):
        points[index] = math.sin(index * 12.9898 + 0.17) * 0.9
    outputs = array("d", [0.0]) * point_count

    # Warm the kernel and allocator, then measure the timed call and peak RSS.
    lib.scalar_batch_evaluate_f64(
        sb.double_pointer(coefficients), len(coefficients),
        sb.ORDER_ASCENDING, sb.double_pointer(points), len(points),
        sb.double_pointer(outputs), None,
    )
    started = time.perf_counter()
    rc = lib.scalar_batch_evaluate_f64(
        sb.double_pointer(coefficients), len(coefficients),
        sb.ORDER_ASCENDING, sb.double_pointer(points), len(points),
        sb.double_pointer(outputs), None,
    )
    elapsed = time.perf_counter() - started
    if rc != 0:
        raise RuntimeError(f"evaluation failed rc={rc}")

    peak_rss_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    current_rss_kib = read_vm_rss_kib()
    io_bytes = (
        len(coefficients) + len(points) + len(outputs)
    ) * 8
    peak_rss_bytes = peak_rss_kib * 1024
    auxiliary_bytes = max(0, peak_rss_bytes - io_bytes)
    auxiliary_ratio = auxiliary_bytes / io_bytes
    rss_share_other = auxiliary_bytes / max(1, peak_rss_bytes)

    passed = auxiliary_ratio < 0.30
    report = {
        "uid": "5-0059",
        "gate": {
            "required_auxiliary_memory_ratio_max": 0.30,
            "auxiliary_bytes_over_input_output": auxiliary_bytes,
            "input_output_bytes": io_bytes,
            "auxiliary_ratio_against_input_output": auxiliary_ratio,
            "auxiliary_ratio_against_peak_rss": rss_share_other,
            "passed": passed,
        },
        "measurement": {
            "points": point_count,
            "degree": args.degree,
            "evaluation_seconds": elapsed,
            "peak_rss_kib": peak_rss_kib,
            "current_vm_rss_kib": current_rss_kib,
            "note": "Peak RSS includes the Python runtime, ctypes and mapped library.",
        },
        "environment": {
            "python": sys.version.split()[0],
            "platform": sys.platform,
            "cpu_count": os.cpu_count(),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"IO bytes={io_bytes:,} peak RSS={peak_rss_kib:,} KiB "
          f"aux ratio={auxiliary_ratio:.3%}")
    print(f"evaluation {elapsed*1000:.2f} ms for {point_count:,} points")
    print(f"report={args.output}")
    if not passed:
        print("MEMORY GATE FAILED", file=sys.stderr)
        return 1
    print("MEMORY GATE PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
