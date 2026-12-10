#!/usr/bin/env python3
"""Acceptance entry point for the JWT/JWS compact decomposer.

It runs the unittest suite and the throughput/memory probe, then writes
``artifacts/acceptance-report.json``.  The process exits non-zero when any
contract check or performance gate fails.
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from jwt_decomposer.benchmark import run_benchmark

ROOT = Path(__file__).resolve().parent
REPORT_PATH = ROOT / "artifacts" / "acceptance-report.json"


def run_unit_tests() -> dict[str, object]:
    suite = unittest.defaultTestLoader.loadTestsFromName("tests.test_decomposer")
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return {
        "tests_run": result.testsRun,
        "failures": len(result.failures),
        "errors": len(result.errors),
        "skipped": len(result.skipped),
        "successful": result.wasSuccessful(),
    }


def main() -> int:
    unit_report = run_unit_tests()
    benchmark_report = run_benchmark(count=50_000, warmup=1_000)

    passed = (
        bool(unit_report["successful"])
        and bool(benchmark_report["throughput_passed"])
        and bool(benchmark_report["memory_passed"])
    )
    report = {
        "uid": "5-0024",
        "component": "jwt_decomposer",
        "status": "passed" if passed else "failed",
        "unit_tests": unit_report,
        "performance": benchmark_report,
        "requirements": {
            "tokens_per_second_min": 50_000,
            "per_token_memory_max_bytes": 64 * 1024,
            "zero_runtime_dependencies": True,
        },
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
