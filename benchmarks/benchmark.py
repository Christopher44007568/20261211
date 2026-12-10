#!/usr/bin/env python3
"""Command-line benchmark entry point."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    import numpy  # noqa: F401
except ModuleNotFoundError:
    sys.path.insert(0, "/home/hj/.local/lib/python3.12/site-packages")

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

from group_clipper.benchmark import run_benchmark  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Run group clipper throughput and resource gates")
    parser.add_argument("--output", default=str(ROOT / "artifacts" / "benchmark-report.json"))
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--rounds", type=int, default=9)
    parser.add_argument("--no-check", action="store_true")
    args = parser.parse_args()

    report = run_benchmark(
        output_path=args.output,
        workers=args.workers,
        rounds=args.rounds,
        check=not args.no_check,
    )
    print(
        f"speedup_median={report['throughput']['speedup_median']:.3f} "
        f"speedup_min={report['throughput']['speedup_min']:.3f} "
        f"scratch_ratio={report['resources']['scratch_ratio_to_parameter_count']:.6f}"
    )
    print(f"report={args.output} status={report['status']}")
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
