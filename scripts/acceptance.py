#!/usr/bin/env python3
"""End-to-end acceptance for the deterministic robust regression C++ component."""

from __future__ import annotations

import importlib.util
import json
import math
import os
import platform
import random
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
LOGS = ARTIFACTS / "logs"
CASES = ARTIFACTS / "cases"
CLI = ROOT / "build" / "rr_cli"
TEST_BIN = ROOT / "build" / "test_robust"
BENCH_BIN = ROOT / "build" / "bench_robust"
BENCH_REPORT = ARTIFACTS / "benchmark-report.json"
REPORT_PATH = ARTIFACTS / "acceptance-report.json"

checks: list[dict[str, Any]] = []


def record(name: str, passed: bool, detail: str = "") -> bool:
    checks.append({"name": name, "passed": bool(passed), "detail": detail})
    print(f"{'PASS' if passed else 'FAIL'}: {name} {detail}")
    return bool(passed)


def run_command(command: list[str], log_path: Path | None = None,
                timeout: float = 300.0) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        command,
        cwd=ROOT,
        text=True,
        capture_output=True,
        timeout=timeout,
        check=False,
    )
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(
            "COMMAND: " + " ".join(command) + "\n\nSTDOUT:\n" + result.stdout +
            "\nSTDERR:\n" + result.stderr,
            encoding="utf-8",
        )
    return result


def load_reference():
    spec = importlib.util.spec_from_file_location(
        "high_precision_reference", ROOT / "scripts" / "high_precision_reference.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def make_case(index: int) -> dict[str, Any]:
    rng = random.Random(510051 + index * 1009)
    specs = [
        dict(n=12, d=2, contamination=0.00, duplicates=0, scale=1.0, tied=False),
        dict(n=16, d=3, contamination=0.30, duplicates=0, scale=1.0, tied=False),
        dict(n=14, d=2, contamination=0.40, duplicates=0, scale=1.0, tied=False),
        dict(n=10, d=3, contamination=0.20, duplicates=4, scale=1.0, tied=False),
        dict(n=16, d=4, contamination=0.25, duplicates=0, scale=1.0, tied=False,
             column_scales=[1e-3, 1.0, 1e3, 10.0]),
        dict(n=10, d=1, contamination=0.40, duplicates=0, scale=1.0, tied=False),
        dict(n=8, d=2, contamination=0.00, duplicates=0, scale=1.0, tied=True),
        dict(n=14, d=4, contamination=0.45, duplicates=0, scale=1.0, tied=False),
    ]
    spec = specs[index]
    n = spec["n"]
    d = spec["d"]
    beta = [0.8 + 0.21 * j for j in range(d)]
    column_scales = spec.get("column_scales", [spec["scale"]] * d)
    rows: list[list[float]] = []
    targets: list[float] = []
    for i in range(n):
        row = [rng.uniform(-2.5, 2.5) * column_scales[j] for j in range(d)]
        prediction = sum(row[j] * beta[j] for j in range(d))
        if spec["tied"]:
            y = [0.2, -0.7, 0.2, 1.1, -0.7, 0.2, 2.0, 1.1][i]
        else:
            y = prediction + rng.gauss(0.0, 0.035)
            if i * 100 // n < int(spec["contamination"] * 100):
                y += rng.choice([-1.0, 1.0]) * rng.uniform(12.0, 35.0)
                row[0] += rng.choice([-1.0, 1.0]) * rng.uniform(8.0, 20.0)
        rows.append(row)
        targets.append(y)
    for duplicate in range(spec["duplicates"]):
        source = duplicate % n
        rows.append(list(rows[source]))
        targets.append(targets[source])
    return {"X": rows, "y": targets, "d": d, "coverage_fraction": 0.5}


def run_cli_json(input_path: Path, output_path: Path,
                 extra_args: list[str] | None = None,
                 expect_rc: int = 0) -> tuple[int, dict[str, Any] | None, str]:
    command = [str(CLI), "fit", "--input", str(input_path),
               "--output", str(output_path), * (extra_args or [])]
    result = run_command(command)
    detail = result.stderr.strip()[-1200:]
    if result.returncode != expect_rc:
        return result.returncode, None, detail
    if not output_path.exists():
        return result.returncode, None, "missing output file; " + detail
    return result.returncode, json.loads(output_path.read_text(encoding="utf-8")), detail


def compare_parity(case_index: int, reference) -> dict[str, float]:
    case = make_case(case_index)
    case_path = CASES / f"parity-{case_index:02d}.json"
    cpp_path = CASES / f"parity-{case_index:02d}.cpp.json"
    ref_path = CASES / f"parity-{case_index:02d}.reference.json"
    payload = dict(case)
    payload.update({
        "n": len(case["y"]),
        "seed_budget": 100000,
        "max_refinements": 64,
        "polish_rounds": 64,
    })
    case_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    rc, cpp, error = run_cli_json(case_path, cpp_path)
    expected = reference.solve_case(payload)
    ref_path.write_text(json.dumps(expected, ensure_ascii=False, indent=2),
                        encoding="utf-8")
    if cpp is None:
        record(f"parity-{case_index:02d}-cli", False, error)
        return {"coeff_error": math.inf, "objective_error": math.inf}

    record(f"parity-{case_index:02d}-status", cpp.get("status") == "ok",
           f"n={cpp.get('n')} d={cpp.get('d')} h={cpp.get('h')}")
    record(f"parity-{case_index:02d}-inliers",
           cpp.get("inlier_indices") == expected["inlier_indices"],
           f"cpp={cpp.get('inlier_indices')} ref={expected['inlier_indices']}")
    record(f"parity-{case_index:02d}-h", cpp.get("h") == expected["h"],
           f"cpp={cpp.get('h')} ref={expected['h']}")

    coeff_errors = []
    for got, want_text in zip(cpp["coefficients"], expected["coefficients_decimal"]):
        want = float(want_text)
        scale = max(1.0, abs(got), abs(want))
        coeff_errors.append(abs(got - want) / scale)
    coeff_error = max(coeff_errors, default=0.0)
    objective_error = abs(cpp["objective"] - expected["objective"]) / max(
        1.0, abs(expected["objective"]))
    record(f"parity-{case_index:02d}-coefficients", coeff_error < 2.0e-7,
           f"max_relative_error={coeff_error:.3e}")
    record(f"parity-{case_index:02d}-objective", objective_error < 1.0e-8,
           f"relative_error={objective_error:.3e}")
    return {"coeff_error": coeff_error, "objective_error": objective_error}


def write_json_case(path: Path, case: dict[str, Any], **options: Any) -> None:
    payload = dict(case)
    payload.update(options)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def test_scenarios() -> None:
    rng = random.Random(510099)
    n, d = 400, 4
    beta = [1.2, -0.8, 0.45, 2.1]
    X, y = [], []
    for i in range(n):
        row = [rng.uniform(-3, 3) for _ in range(d)]
        value = sum(row[j] * beta[j] for j in range(d)) + rng.gauss(0, 0.04)
        if i * 100 // n < 45:
            value += rng.choice([-1, 1]) * rng.uniform(20, 45)
            row[0] += rng.choice([-1, 1]) * rng.uniform(8, 18)
        X.append(row)
        y.append(value)
    high_path = CASES / "scenario-high-contamination.json"
    high_out = CASES / "scenario-high-contamination.json.out"
    write_json_case(high_path, {"X": X, "y": y, "d": d})
    rc, result, error = run_cli_json(high_path, high_out)
    if result is not None:
        record("scenario-high-status", result["status"] == "ok", error)
        record("scenario-high-h", result["h"] == 200, f"h={result['h']}")
        errors = [abs(result["coefficients"][j] - beta[j]) / max(1, abs(beta[j]))
                  for j in range(d)]
        record("scenario-high-recovers-beta", max(errors) < 0.12,
               f"coeff={result['coefficients']} max_rel={max(errors):.3e}")
        record("scenario-high-inlier-cardinality",
               len(result["inlier_indices"]) == 200 and
               len(set(result["inlier_indices"])) == 200)

    # Determinism on the same fixed input.
    second_out = CASES / "scenario-high-contamination.second.json"
    rc2, second, error2 = run_cli_json(high_path, second_out)
    if result is not None and second is not None:
        same = (result["coefficients"] == second["coefficients"] and
                result["inlier_indices"] == second["inlier_indices"] and
                result["objective"] == second["objective"])
        record("scenario-repeated-run-identical", same, error2)
        record("scenario-output-bytes-identical",
               high_out.read_bytes() == second_out.read_bytes())

    # Positive global scale invariance.
    scale = 1.0e6
    scaled_case = {
        "X": [[value * scale for value in row] for row in X],
        "y": [value * scale for value in y],
        "d": d,
    }
    scaled_path = CASES / "scenario-scale.json"
    scaled_out = CASES / "scenario-scale.json.out"
    write_json_case(scaled_path, scaled_case)
    _, scaled, error = run_cli_json(scaled_path, scaled_out)
    if result is not None and scaled is not None:
        record("scenario-scale-inlier-set",
               scaled["inlier_indices"] == result["inlier_indices"], error)
        coeff_error = max(
            abs(scaled["coefficients"][j] - result["coefficients"][j]) /
            max(1.0, abs(result["coefficients"][j]))
            for j in range(d))
        record("scenario-scale-coefficients", coeff_error < 1.0e-6,
               f"max_relative_error={coeff_error:.3e}")
        objective_ratio = scaled["objective"] / result["objective"]
        record("scenario-scale-objective",
               abs(objective_ratio - scale * scale) / (scale * scale) < 1.0e-6,
               f"objective_scale_ratio={objective_ratio:.12g}")

    empty_path = CASES / "scenario-empty.json"
    empty_out = CASES / "scenario-empty.json.out"
    write_json_case(empty_path, {"X": [], "y": [], "d": 3})
    rc, empty, error = run_cli_json(empty_path, empty_out)
    record("scenario-empty-rc", rc == 0, f"rc={rc} {error}")
    if empty is not None:
        record("scenario-empty-status", empty["status"] == "empty_matrix",
               empty.get("status", ""))
        record("scenario-empty-output",
               empty["coefficients"] == [] and empty["inlier_indices"] == [])

    zero_path = CASES / "scenario-zero-columns.json"
    zero_out = CASES / "scenario-zero-columns.json.out"
    write_json_case(zero_path, {"y": [3.0, 1.0, 2.0, 1.0, 4.0], "d": 0})
    rc, zero, error = run_cli_json(zero_path, zero_out)
    record("scenario-zero-columns-rc", rc == 0, error)
    if zero is not None:
        record("scenario-zero-columns-tie-order",
               zero["inlier_indices"] == [1, 2, 3],
               str(zero["inlier_indices"]))


def test_recovery() -> None:
    rng = random.Random(510077)
    n, d = 320, 4
    beta = [0.9, -1.4, 0.6, 1.7]
    X, y = [], []
    for i in range(n):
        row = [rng.uniform(-3, 3) for _ in range(d)]
        value = sum(row[j] * beta[j] for j in range(d)) + rng.gauss(0, 0.05)
        if i * 100 // n < 42:
            value += rng.choice([-1, 1]) * rng.uniform(15, 40)
        X.append(row)
        y.append(value)
    case_path = CASES / "recovery-case.json"
    write_json_case(case_path, {"X": X, "y": y, "d": d})
    baseline_out = CASES / "recovery-baseline.json"
    baseline_cp = CASES / "recovery-baseline.rrcp"
    crash_out = CASES / "recovery-crashed.json"
    crash_cp = CASES / "recovery-interrupted.rrcp"
    recovered_out = CASES / "recovery-resumed.json"
    common = ["--seed-budget", "24", "--max-refinements", "3",
              "--polish-rounds", "24"]

    rc, baseline, error = run_cli_json(
        case_path, baseline_out,
        ["--checkpoint", str(baseline_cp), *common])
    record("recovery-baseline", rc == 0 and baseline is not None, error)

    crash_command = [str(CLI), "fit", "--input", str(case_path),
                     "--output", str(crash_out), "--checkpoint", str(crash_cp),
                     *common, "--crash-after-seed", "7"]
    crash_result = run_command(crash_command)
    record("recovery-simulated-kill-137", crash_result.returncode == 137,
           crash_result.stderr.strip()[-300:])
    record("recovery-checkpoint-durable", crash_cp.exists() and crash_cp.stat().st_size > 0)

    rc, recovered, error = run_cli_json(
        case_path, recovered_out,
        ["--checkpoint", str(crash_cp), "--resume"])
    record("recovery-resume-rc", rc == 0 and recovered is not None, error)
    if baseline is not None and recovered is not None:
        keys = ["coefficients", "objective", "objective_mean", "robust_scale",
                "inlier_indices", "selected_seed", "seeds_evaluated",
                "max_cstep_rounds", "total_cstep_rounds", "auxiliary_bytes"]
        mismatches = [key for key in keys if baseline.get(key) != recovered.get(key)]
        record("recovery-same-solution", not mismatches,
               "mismatches=" + ",".join(mismatches))
        record("recovery-no-second-solution",
               recovered.get("inlier_indices") == baseline.get("inlier_indices") and
               recovered.get("coefficients") == baseline.get("coefficients"))


def test_extreme_contamination() -> None:
    # The default 50% LTS coverage targets the common <=45% contamination range.
    # An explicit lower fixed coverage provides a high-breakdown path for 65%.
    rng = random.Random(7065)
    n, d = 320, 4
    contamination = 0.65
    beta = [1.1, -0.9, 0.5, 1.8]
    X: list[list[float]] = []
    y: list[float] = []
    outlier_indices: set[int] = set()
    for i in range(n):
        row = [rng.uniform(-3.0, 3.0) for _ in range(d)]
        value = sum(row[j] * beta[j] for j in range(d)) + rng.gauss(0.0, 0.04)
        is_outlier = i * 100 // n < int(contamination * 100)
        if is_outlier:
            outlier_indices.add(i)
            value += rng.choice([-1.0, 1.0]) * rng.uniform(20.0, 50.0)
            row[0] += rng.choice([-1.0, 1.0]) * rng.uniform(10.0, 25.0)
        X.append(row)
        y.append(value)

    case_path = CASES / "extreme-contamination-65.json"
    output_path = CASES / "extreme-contamination-65.json.out"
    write_json_case(case_path, {"X": X, "y": y, "d": d})
    rc, result, error = run_cli_json(
        case_path,
        output_path,
        ["--coverage-fraction", "0.25", "--seed-budget", "96",
         "--max-refinements", "6", "--polish-rounds", "48"],
    )
    if result is None:
        record("extreme-65-cli", False, error)
        return
    relative_beta_error = max(
        abs(result["coefficients"][j] - beta[j]) / max(1.0, abs(beta[j]))
        for j in range(d))
    inliers = set(result["inlier_indices"])
    clean = set(range(n)) - outlier_indices
    precision = len(inliers & clean) / max(1, len(inliers))
    record("extreme-65-recovery",
           rc == 0 and result["status"] == "ok" and relative_beta_error < 0.02,
           f"relative_beta_error={relative_beta_error:.4e}")
    record("extreme-65-inlier-purity", precision > 0.95,
           f"precision={precision:.3f} h={result['h']}")


def main() -> int:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    CASES.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    build = run_command(["make", "-C", str(ROOT), "all"],
                        LOGS / "build.log", timeout=240)
    record("build-all", build.returncode == 0, build.stderr.strip()[-500:])
    if build.returncode != 0:
        write_report(started, None, None)
        return 1

    tests = run_command([str(TEST_BIN)], LOGS / "unit-tests.log", timeout=120)
    test_text = tests.stdout + tests.stderr
    record("cpp-unit-tests", tests.returncode == 0 and
           "ALL_ROBUST_TESTS_PASSED" in test_text, test_text.strip().splitlines()[-1:] )

    benchmark = run_command([str(BENCH_BIN), "--json", str(BENCH_REPORT)],
                            LOGS / "benchmark.log", timeout=240)
    record("benchmark-process", benchmark.returncode == 0,
           benchmark.stdout.strip().splitlines()[-1:] )
    benchmark_report = None
    if BENCH_REPORT.exists():
        benchmark_report = json.loads(BENCH_REPORT.read_text(encoding="utf-8"))
        for case in benchmark_report.get("cases", []):
            record(
                f"performance-{case['n']}x{case['d']}-p99",
                case["p99_ms"] < 60.0 and case["latency_passed"],
                f"p99={case['p99_ms']:.3f}ms")
            record(
                f"memory-{case['n']}x{case['d']}-ratio",
                case["auxiliary_to_design_ratio"] <= 1.5 and case["memory_passed"],
                f"aux/design={case['auxiliary_to_design_ratio']:.3f}")

    reference = load_reference()
    parity_errors = []
    for index in range(8):
        parity_errors.append(compare_parity(index, reference))
    max_coeff = max((item["coeff_error"] for item in parity_errors), default=math.inf)
    max_objective = max((item["objective_error"] for item in parity_errors),
                        default=math.inf)
    record("high-precision-parity-summary",
           max_coeff < 2.0e-7 and max_objective < 1.0e-8,
           f"max_coeff_rel={max_coeff:.3e} max_objective_rel={max_objective:.3e}")

    test_scenarios()
    test_extreme_contamination()
    test_recovery()

    return write_report(started, benchmark_report,
                        {"max_coefficient_relative_error": max_coeff,
                         "max_objective_relative_error": max_objective})


def write_report(started: float, benchmark_report: dict[str, Any] | None,
                 parity_summary: dict[str, float] | None) -> int:
    passed = sum(1 for check in checks if check["passed"])
    failed = len(checks) - passed
    report = {
        "uid": "5-0051",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "checks_total": len(checks),
        "checks_passed": passed,
        "checks_failed": failed,
        "overall_pass": failed == 0,
        "parity": parity_summary or {},
        "benchmark": benchmark_report,
        "checks": checks,
    }
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                           encoding="utf-8")
    print(f"\nAcceptance {passed}/{len(checks)} checks passed; report={REPORT_PATH}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
