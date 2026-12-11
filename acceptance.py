#!/usr/bin/env python3
"""End-to-end acceptance entry point for the complex FFT batch kernel."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"


def record(name: str, passed: bool, detail: str, metrics: dict | None = None) -> dict:
    item = {
        "name": name,
        "passed": bool(passed),
        "detail": detail,
        "metrics": metrics or {},
    }
    print(f"[{'PASS' if passed else 'FAIL'}] {name}: {detail}", flush=True)
    return item


def run_process(name: str, command: list[str], timeout: int = 600) -> tuple[bool, dict]:
    started = time.perf_counter()
    process = subprocess.run(
        command,
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
        timeout=timeout,
    )
    elapsed = time.perf_counter() - started
    output = process.stdout or ""
    tail = "\n".join(output.splitlines()[-40:])
    print(tail, flush=True)
    return process.returncode == 0, {
        "returncode": process.returncode,
        "elapsed_seconds": elapsed,
        "output_tail": tail,
    }


def run_unit_tests() -> tuple[dict, bool]:
    passed, metrics = run_process(
        "unit-tests",
        [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
        timeout=300,
    )
    return record(
        "unit-and-contract-tests",
        passed,
        "unittest suite covers empty, single, mixed lengths, tail bins, high-precision "
        "parity, extreme amplitudes, batch isolation, and non-finite inputs",
        metrics,
    ), passed


def run_performance() -> tuple[dict, bool]:
    report_path = ARTIFACTS / "benchmark.json"
    passed, metrics = run_process(
        "performance",
        [sys.executable, str(ROOT / "bench" / "benchmark.py"), "--output", str(report_path)],
        timeout=600,
    )
    summary = {"script_metrics": metrics}
    gate_passed = False
    if report_path.exists():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        summary["report"] = {
            "all_passed": report.get("all_passed"),
            "cases": [
                {
                    "name": case["name"],
                    "speedup": case["speedup"],
                    "passed": case["passed"],
                    "fft_best_seconds": case["fft_best_seconds"],
                    "naive_best_seconds": case["naive_best_seconds"],
                }
                for case in report.get("cases", [])
            ],
        }
        required_case = next(
            (case for case in report.get("cases", []) if case["name"] == "nonpower-batch-32x1000"),
            None,
        )
        gate_passed = bool(
            report.get("all_passed")
            and required_case is not None
            and required_case["speedup"] >= 20.0
        )
    return record(
        "performance-gate-20x",
        passed and gate_passed,
        "same C++ buffers and same-language naive DFT; required non-power batch is at least 20x",
        summary,
    ), passed and gate_passed


def run_memory() -> tuple[dict, bool]:
    report_path = ARTIFACTS / "memory_report.json"
    passed, metrics = run_process(
        "memory",
        [sys.executable, str(ROOT / "bench" / "memory_check.py"), "--output", str(report_path)],
        timeout=120,
    )
    summary = {"script_metrics": metrics}
    report_passed = False
    if report_path.exists():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        report_passed = bool(report.get("all_passed"))
        summary["report"] = report
    return record(
        "resource-gate-below-two-complex-arrays",
        passed and report_passed,
        "kernel-owned scratch is below 2 * B*N*16 bytes for every measured batch",
        summary,
    ), passed and report_passed


def main() -> int:
    ARTIFACTS.mkdir(exist_ok=True)
    unit_record, unit_passed = run_unit_tests()
    performance_record, performance_passed = run_performance()
    memory_record, memory_passed = run_memory()

    records = [unit_record, performance_record, memory_record]
    all_passed = unit_passed and performance_passed and memory_passed
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "uid": "5-0043",
        "all_passed": all_passed,
        "records": records,
    }
    report_path = ARTIFACTS / "acceptance_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(f"acceptance report: {report_path}", flush=True)
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
