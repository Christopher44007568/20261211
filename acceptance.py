#!/usr/bin/env python3
"""End-to-end acceptance for the exact sliding median project.

The script is Python standard-library only.  It builds the C++17 CLI and test
binary, compares CLI outputs against an independent whole-range sort reference,
covers empty/single/odd/even/duplicate/non-finite/removal/batch cases, and
checks the 10x throughput and 1.2x compact-memory contracts.
"""

from __future__ import annotations

import json
import math
import os
import platform
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
ARTIFACTS.mkdir(parents=True, exist_ok=True)
BIN = ROOT / "build" / "sliding-median"
TEST_BIN = ROOT / "build" / "test_sliding_median"
BENCH_REPORT = ARTIFACTS / "benchmark-report.json"
ACCEPTANCE_REPORT = ARTIFACTS / "acceptance-report.json"

UINT64_MASK = (1 << 64) - 1
SIGN_BIT = 1 << 63


class CheckReporter:
    def __init__(self) -> None:
        self.checks: list[dict[str, Any]] = []
        self.failures: list[dict[str, Any]] = []

    def check(self, name: str, passed: bool, details: Any = None) -> bool:
        record = {
            "name": name,
            "passed": bool(passed),
            "details": details,
        }
        self.checks.append(record)
        if passed:
            print(f"PASS {name}")
        else:
            print(f"FAIL {name}: {details}")
            self.failures.append(record)
        return bool(passed)


def run_command(command: list[str], timeout: int = 300) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        cwd=str(ROOT),
        text=True,
        capture_output=True,
        timeout=timeout,
        check=False,
    )


def order_key(value: float) -> int:
    """Independent implementation of the C++ canonical total order."""
    if math.isnan(value):
        return UINT64_MASK
    bits = int.from_bytes(struct.pack(">d", value), byteorder="big", signed=False)
    if bits & SIGN_BIT:
        return (~bits) & UINT64_MASK
    return bits | SIGN_BIT


def reference_median(window: list[float], policy: str) -> float | None:
    count = len(window)
    if count == 0:
        return None
    if policy == "propagate" and any(math.isnan(value) for value in window):
        return math.nan

    ordered = sorted(window, key=order_key)
    if count % 2 == 1:
        return ordered[count // 2]
    return (ordered[count // 2 - 1] + ordered[count // 2]) / 2.0


def expected_results(values: list[float], window: int, mode: str, policy: str) -> list[float | None]:
    if mode == "rolling":
        expected: list[float | None] = []
        for end in range(1, len(values) + 1):
            start = end if window == 0 else max(0, end - window)
            expected.append(reference_median(values[start:end], policy))
        return expected

    if mode != "complete":
        raise ValueError(f"unknown mode {mode}")
    if window == 0:
        raise ValueError("complete mode requires a positive window")
    if len(values) < window:
        return []
    return [
        reference_median(values[start : start + window], policy)
        for start in range(len(values) - window + 1)
    ]


def value_token(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, float):
        if math.isnan(value):
            return "nan"
        if math.isinf(value):
            return "inf" if value > 0 else "-inf"
    return repr(value)


def parse_csv_output(text: str) -> list[float | None]:
    result: list[float | None] = []
    for line in text.splitlines():
        if line == "":
            result.append(None)
        else:
            try:
                result.append(float(line))
            except ValueError as error:
                raise RuntimeError(f"cannot parse CLI CSV result line {line!r}") from error
    return result


def values_match(actual: Any, expected: float | None) -> bool:
    if expected is None:
        return actual is None
    if not isinstance(actual, (int, float)):
        return False
    actual_float = float(actual)
    if math.isnan(expected):
        return math.isnan(actual_float)
    if math.isinf(expected):
        return (
            math.isinf(actual_float)
            and math.copysign(1.0, actual_float) == math.copysign(1.0, expected)
        )
    return actual_float == expected


def compare_results(actual: list[Any], expected: list[float | None]) -> list[dict[str, Any]]:
    mismatches: list[dict[str, Any]] = []
    if len(actual) != len(expected):
        mismatches.append({"kind": "length", "actual": len(actual), "expected": len(expected)})
        return mismatches

    for index, (actual_value, expected_value) in enumerate(zip(actual, expected)):
        if not values_match(actual_value, expected_value):
            mismatches.append(
                {
                    "index": index,
                    "actual": actual_value,
                    "expected": expected_value,
                }
            )
            if len(mismatches) >= 12:
                break
    return mismatches


def check_cli_case(
    reporter: CheckReporter,
    case_id: str,
    values: list[Any],
    window: int,
    mode: str,
    policy: str,
    output_format: str = "csv",
) -> int:
    expected = expected_results([float(v) if not isinstance(v, str) else v for v in values],
                               window, mode, policy)

    with tempfile.TemporaryDirectory(prefix="sliding-median-") as temporary:
        input_path = Path(temporary) / "input.txt"
        input_path.write_text(
            "\n".join(value_token(value) for value in values) + "\n",
            encoding="utf-8",
        )

        command = [
            str(BIN),
            "run",
            "--input",
            str(input_path),
            "--window",
            str(window),
            "--mode",
            mode,
            "--policy",
            policy,
            "--format",
            output_format,
        ]
        process = run_command(command, timeout=60)
        if process.returncode != 0:
            reporter.check(case_id, False, {"returncode": process.returncode, "stderr": process.stderr})
            return 0

        if output_format == "csv":
            actual = parse_csv_output(process.stdout)
        else:
            constants = {
                "NaN": math.nan,
                "Infinity": math.inf,
                "-Infinity": -math.inf,
            }
            actual = json.loads(process.stdout, parse_constant=lambda token: constants[token])

    mismatches = compare_results(actual, expected)
    details = {
        "window": window,
        "mode": mode,
        "policy": policy,
        "format": output_format,
        "result_count": len(expected),
        "mismatches": mismatches,
    }
    reporter.check(case_id, not mismatches, details if mismatches else None)
    return len(expected)


def build_native(reporter: CheckReporter) -> tuple[bool, str]:
    compiler = shutil.which("g++") or shutil.which("c++")
    if compiler is None:
        reporter.check("native-compiler-available", False, "g++ or c++ not found")
        return False, "unknown"

    compiler_version = run_command([compiler, "--version"], timeout=30).stdout.splitlines()[0]
    process = run_command(["make", "-C", str(ROOT), "all", "test"], timeout=240)
    log_path = ARTIFACTS / "cpp-build-test.log"
    log_path.write_text(
        "$ make -C " + str(ROOT) + " all test\n\n"
        f"STDOUT:\n{process.stdout}\n\nSTDERR:\n{process.stderr}\n",
        encoding="utf-8",
    )

    build_ok = process.returncode == 0 and TEST_BIN.exists() and BIN.exists()
    test_output_ok = "0 failures" in process.stdout
    reporter.check("c++-build-and-unit-tests", build_ok and test_output_ok, {
        "returncode": process.returncode,
        "compiler": compiler_version,
        "log": str(log_path),
        "tail": process.stdout[-2000:],
        "stderr_tail": process.stderr[-2000:],
    })
    return build_ok and test_output_ok, compiler_version


def run_parity_matrix(reporter: CheckReporter) -> int:
    edge_values: list[Any] = [
        0.0,
        -0.0,
        1.0,
        -1.0,
        2.0,
        2.0,
        -2.0,
        math.inf,
        -math.inf,
        math.nan,
        1.0e308,
        -1.0e308,
        1.0e-308,
        0.0000000001,
    ]

    case_count = 0
    edge_windows = [1, 2, 3, 4, 5, 6, 7, len(edge_values)]
    for window in edge_windows:
        for policy in ("canonical", "propagate"):
            for mode in ("complete", "rolling"):
                case_id = f"edge-w{window}-{mode}-{policy}"
                case_count += check_cli_case(
                    reporter, case_id, edge_values, window, mode, policy
                )

    check_cli_case(
        reporter,
        "empty-range-vs-zero-value",
        [0.0],
        1,
        "rolling",
        "canonical",
    )
    case_count += 1
    check_cli_case(
        reporter,
        "zero-window-is-empty-not-zero",
        [0.0],
        0,
        "rolling",
        "canonical",
    )
    case_count += 1
    check_cli_case(
        reporter,
        "empty-input-rolling",
        [],
        1,
        "rolling",
        "canonical",
    )
    case_count += 0
    check_cli_case(
        reporter,
        "json-null-and-nonfinite-contract",
        edge_values,
        3,
        "complete",
        "canonical",
        output_format="json",
    )
    case_count += len(edge_values) - 3 + 1

    rng = random.Random(20261211)
    small_alphabet = [-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5]
    random_values: list[Any] = []
    for _ in range(2400):
        kind = rng.randrange(7)
        if kind < 3:
            random_values.append(float(rng.choice(small_alphabet)))
        elif kind == 3:
            random_values.append(rng.uniform(-1000.0, 1000.0))
        elif kind == 4:
            random_values.append(rng.choice([math.inf, -math.inf, math.nan]))
        elif kind == 5:
            random_values.append(rng.choice([1.0e308, -1.0e308, 1.0e-308, -1.0e-308]))
        else:
            random_values.append(float(rng.randint(-10**9, 10**9)))

    for window in (1, 2, 3, 16, 17, 64, 65, 128):
        for policy in ("canonical", "propagate"):
            case_id = f"random-complete-w{window}-{policy}"
            case_count += check_cli_case(
                reporter, case_id, random_values, window, "complete", policy
            )

    for window in (1, 3, 17, 65):
        case_id = f"random-rolling-w{window}-canonical"
        case_count += check_cli_case(
            reporter, case_id, random_values, window, "rolling", "canonical"
        )

    return case_count


def run_performance_gate(reporter: CheckReporter) -> dict[str, Any] | None:
    command = [
        str(BIN),
        "bench",
        "--n",
        "120000",
        "--window",
        "512",
        "--rounds",
        "3",
        "--seed",
        "20261211",
        "--output",
        str(BENCH_REPORT),
    ]
    started = time.perf_counter()
    process = run_command(command, timeout=300)
    elapsed = time.perf_counter() - started
    (ARTIFACTS / "benchmark-run.log").write_text(
        "$ " + " ".join(command) + f"\nwall_seconds={elapsed:.3f}\n\n"
        f"STDOUT:\n{process.stdout}\n\nSTDERR:\n{process.stderr}\n",
        encoding="utf-8",
    )

    if process.returncode != 0 or not BENCH_REPORT.exists():
        reporter.check("performance-benchmark-execution", False, {
            "returncode": process.returncode,
            "stderr": process.stderr[-4000:],
        })
        return None

    report = json.loads(BENCH_REPORT.read_text(encoding="utf-8"))
    speedup = float(report["median_speedup"])
    memory_ratio = float(report["memory_ratio"])
    checksum_matches = bool(report["checksum_matches"])

    reporter.check(
        "throughput-at-least-10x-per-range-sort",
        speedup >= 10.0,
        {
            "median_speedup": speedup,
            "round_speedups": [round_item["speedup"] for round_item in report["rounds"]],
            "median_naive_results_per_second": report["median_naive_results_per_second"],
            "median_optimized_results_per_second": report["median_optimized_results_per_second"],
        },
    )
    reporter.check(
        "compact-window-memory-below-1.2x-payload",
        memory_ratio < 1.2,
        {
            "memory_ratio": memory_ratio,
            "window_payload_bytes": report["window_payload_bytes"],
            "optimized_order_buffer_bytes": report["optimized_order_buffer_bytes"],
            "metric": "contiguous ordered scanner capacity divided by W * sizeof(double)",
        },
    )
    reporter.check("benchmark-checksum-consistency", checksum_matches, report.get("checksum_matches"))
    return report


def run_benchmark_suite(reporter: CheckReporter) -> list[dict[str, Any]]:
    suite: list[dict[str, Any]] = []
    for window in (16, 64, 256, 1024):
        report_path = ARTIFACTS / f"benchmark-suite-w{window}.json"
        command = [
            str(BIN),
            "bench",
            "--n",
            "60000",
            "--window",
            str(window),
            "--rounds",
            "1",
            "--seed",
            "20261211",
            "--output",
            str(report_path),
        ]
        process = run_command(command, timeout=240)
        if process.returncode != 0 or not report_path.exists():
            reporter.check(
                f"benchmark-suite-w{window}-execution",
                False,
                {"returncode": process.returncode, "stderr": process.stderr[-2000:]},
            )
            continue

        report = json.loads(report_path.read_text(encoding="utf-8"))
        speedup = float(report["median_speedup"])
        suite.append({"window": window, **report})
        reporter.check(
            f"benchmark-suite-w{window}-execution",
            True,
            {"speedup": speedup, "memory_ratio": report["memory_ratio"]},
        )
        if window >= 64:
            reporter.check(
                f"benchmark-suite-w{window}-at-least-10x",
                speedup >= 10.0,
                {"speedup": speedup},
            )

    (ARTIFACTS / "benchmark-suite.json").write_text(
        json.dumps(suite, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return suite


def main() -> int:
    started_at = time.time()
    reporter = CheckReporter()
    build_ok, compiler_version = build_native(reporter)

    parity_case_count = 0
    benchmark_report: dict[str, Any] | None = None
    benchmark_suite: list[dict[str, Any]] = []
    if build_ok:
        parity_case_count = run_parity_matrix(reporter)
        benchmark_report = run_performance_gate(reporter)
        benchmark_suite = run_benchmark_suite(reporter)
    else:
        reporter.check("parity-matrix-skipped-after-build-failure", False)
        reporter.check("performance-gate-skipped-after-build-failure", False)

    passed = sum(1 for check in reporter.checks if check["passed"])
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "uid": "5-0075",
        "project": "exact-sliding-median-cpp17",
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "compiler": compiler_version,
        "elapsed_seconds": round(time.time() - started_at, 3),
        "checks_total": len(reporter.checks),
        "checks_passed": passed,
        "checks_failed": len(reporter.failures),
        "parity_result_count_compared": parity_case_count,
        "overall_pass": not reporter.failures,
        "benchmark": benchmark_report,
        "benchmark_suite": benchmark_suite,
        "checks": reporter.checks,
        "failures": reporter.failures,
    }
    ACCEPTANCE_REPORT.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(
        f"\nAcceptance summary: {passed}/{len(reporter.checks)} checks passed, "
        f"{parity_case_count} result positions compared. Report: {ACCEPTANCE_REPORT}"
    )
    return 0 if not reporter.failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
