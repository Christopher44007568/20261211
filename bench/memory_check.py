#!/usr/bin/env python3
"""Check kernel-owned scratch memory against one complex128 batch array.

One complex array for a batch of B rows of length N contains B*N complex
values and therefore B*N*16 bytes.  The requirement is that working resources
stay below twice that size.  Input and output arrays are caller-owned data;
this checker measures the native kernel's additional scratch allocation using
the same selection logic exported by the C ABI.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from complex_fft_batch._native import lib, version  # noqa: E402

COMPLEX128_BYTES = 16
MEMORY_MULTIPLIER_GATE = 2.0

CASES = [
    {"name": "power2-batch-64x1024", "batch": 64, "n": 1024},
    {"name": "power2-batch-64x4096", "batch": 64, "n": 4096},
    {"name": "nonpower-batch-32x1000", "batch": 32, "n": 1000},
    {"name": "tail-nonpower-batch-4x1023", "batch": 4, "n": 1023},
    {"name": "nonpower-batch-8x997", "batch": 8, "n": 997},
]


def check_case(case: dict) -> dict:
    batch = case["batch"]
    n = case["n"]
    complex_array_bytes = batch * n * COMPLEX128_BYTES
    scratch_bytes = int(lib.cfb_estimated_scratch_bytes(batch, n))
    limit_bytes = int(MEMORY_MULTIPLIER_GATE * complex_array_bytes)
    ratio = scratch_bytes / complex_array_bytes
    passed = scratch_bytes < limit_bytes
    return {
        "name": case["name"],
        "batch": batch,
        "n": n,
        "complex_samples": batch * n,
        "complex_array_bytes": complex_array_bytes,
        "kernel_scratch_bytes": scratch_bytes,
        "twice_complex_array_limit_bytes": limit_bytes,
        "scratch_to_one_complex_array_ratio": ratio,
        "gate_multiplier": MEMORY_MULTIPLIER_GATE,
        "passed": passed,
        "note": (
            "power-of-two path is in-place on the caller output and uses no "
            "large heap scratch; long non-power batches reuse one Bluestein "
            "kernel spectrum and one padded work array across rows."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts" / "memory_report.json")
    args = parser.parse_args()

    results = [check_case(case) for case in CASES]
    report = {
        "kernel_version": version(),
        "complex_dtype_bytes": COMPLEX128_BYTES,
        "gate": "kernel_scratch_bytes < 2 * batch*N*16",
        "cases": results,
        "all_passed": all(item["passed"] for item in results),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")

    print(f"{'case':32s} {'complex KiB':>12s} {'scratch KiB':>12s} {'ratio':>8s} {'gate':>6s}")
    for item in results:
        print(
            f"{item['name']:32s} "
            f"{item['complex_array_bytes'] / 1024:12.2f} "
            f"{item['kernel_scratch_bytes'] / 1024:12.2f} "
            f"{item['scratch_to_one_complex_array_ratio']:8.3f} "
            f"{'PASS' if item['passed'] else 'FAIL':>6s}"
        )
    print(f"report: {args.output}")
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
