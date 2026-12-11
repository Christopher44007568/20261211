#!/usr/bin/env python3
"""End-to-end acceptance for the UID5-0064 empirical-likelihood C++ feature.

The script builds the C++ library and native tests, compares the ctypes ABI
with the independent Decimal reference, and runs the latency/memory bench.
"""

from __future__ import annotations

import ctypes
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "reference"))

from high_precision_reference import empirical_likelihood_interval  # noqa: E402


class ElOptionsC(ctypes.Structure):
    _fields_ = [
        ("confidence", ctypes.c_double),
        ("max_lambda_iterations", ctypes.c_int32),
        ("max_endpoint_iterations", ctypes.c_int32),
        ("lambda_residual_tolerance", ctypes.c_double),
        ("endpoint_tolerance", ctypes.c_double),
        ("flags", ctypes.c_int32),
        ("reserved", ctypes.c_int32),
    ]


class ElResultC(ctypes.Structure):
    _fields_ = [
        ("status", ctypes.c_int32),
        ("converged", ctypes.c_int32),
        ("degenerate", ctypes.c_int32),
        ("reserved", ctypes.c_int32),
        ("confidence", ctypes.c_double),
        ("critical_value", ctypes.c_double),
        ("center", ctypes.c_double),
        ("lower", ctypes.c_double),
        ("upper", ctypes.c_double),
        ("lambda_lower", ctypes.c_double),
        ("lambda_upper", ctypes.c_double),
        ("statistic_lower", ctypes.c_double),
        ("statistic_upper", ctypes.c_double),
        ("residual_lower", ctypes.c_double),
        ("residual_upper", ctypes.c_double),
        ("input_count", ctypes.c_uint64),
        ("valid_count", ctypes.c_uint64),
        ("missing_count", ctypes.c_uint64),
        ("zero_weight_count", ctypes.c_uint64),
        ("lambda_iterations_lower", ctypes.c_int32),
        ("lambda_iterations_upper", ctypes.c_int32),
        ("endpoint_iterations_lower", ctypes.c_int32),
        ("endpoint_iterations_upper", ctypes.c_int32),
        ("message", ctypes.c_char * 256),
    ]


def run_command(command: list[str], *, timeout: int = 240) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        cwd=ROOT,
        text=True,
        capture_output=True,
        timeout=timeout,
        check=False,
    )


def load_native() -> ctypes.CDLL:
    library_path = ROOT / "build" / "libel_interval.so"
    library = ctypes.CDLL(str(library_path))
    library.el_estimate_c.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ElOptionsC),
        ctypes.POINTER(ElResultC),
    ]
    library.el_estimate_c.restype = ctypes.c_int
    library.el_status_name_c.argtypes = [ctypes.c_int]
    library.el_status_name_c.restype = ctypes.c_char_p
    return library


def call_native(
    library: ctypes.CDLL,
    values: list[float],
    weights: list[float] | None,
    observed: list[int] | None,
) -> ElResultC:
    value_array = (ctypes.c_double * len(values))(*values) if values else None
    weight_array = (ctypes.c_double * len(weights))(*weights) if weights else None
    observed_array = (ctypes.c_uint8 * len(observed))(*observed) if observed else None
    options = ElOptionsC(
        0.95, 400, 120, 1.0e-16, 1.0e-17, 0, 0
    )
    result = ElResultC()
    rc = library.el_estimate_c(
        value_array,
        len(values),
        weight_array,
        observed_array,
        ctypes.byref(options),
        ctypes.byref(result),
    )
    result.rc = rc  # type: ignore[attr-defined]
    return result


def relative_error(actual: float, expected: float) -> float:
    scale = max(1.0, abs(actual), abs(expected))
    return abs(actual - expected) / scale


def fixed_cases() -> list[dict[str, object]]:
    return [
        {"label": "symmetric-four", "values": [0.0, 1.0, 2.0, 3.0]},
        {"label": "constant-three", "values": [7.0, 7.0, 7.0]},
        {"label": "single", "values": [42.0]},
        {"label": "nan-missing", "values": [1.0, 2.0, float("nan"), 4.0]},
        {
            "label": "masked-missing",
            "values": [1.0, 999.0, 3.0, 4.0],
            "observed": [1, 0, 1, 1],
        },
        {
            "label": "weighted-replication",
            "values": [1.0, 2.0, 3.0],
            "weights": [2.0, 1.0, 1.0],
        },
        {"label": "extreme-value", "values": [0.0, 1.0, 2.0, 1.0e12]},
        {"label": "tiny-value", "values": [1.0e-12, 2.0e-12, 3.0e-12, 4.0e-12]},
        {
            "label": "moderate-extreme-weights",
            "values": [0.0, 1.0, 2.0],
            "weights": [0.1, 1.0, 10.0],
        },
        {
            "label": "scale-transform",
            "values": [3.0 * x - 2.0 for x in [0.0, 1.0, 2.0, 5.0, 11.0]],
        },
        {
            "label": "decreasing-affine-transform",
            "values": [5.0 - 2.0 * x for x in [0.0, 1.0, 2.0, 5.0, 11.0]],
        },
        {
            "label": "positive-monotone-exp",
            "values": [math.exp(x) for x in [0.1, 0.4, 0.9, 1.7, 2.5]],
        },
    ]


def random_case(rng: random.Random, index: int) -> dict[str, object]:
    n = rng.choice([1, 2, 3, 4, 7, 11, 23, 47, 89, 127, rng.randint(1, 140)])
    kind = index % 6
    values: list[float] = []
    for _ in range(n):
        if kind == 0:
            value = rng.gauss(0.0, 1.0)
        elif kind == 1:
            value = rng.uniform(-10.0, 10.0)
        elif kind == 2:
            value = rng.expovariate(1.5)
        elif kind == 3:
            value = float(rng.randint(-10, 10))
        elif kind == 4:
            exponent = rng.randint(-2, 2)
            value = rng.gauss(0.0, 3.0) * (10.0 ** exponent)
        else:
            value = 1.0e8 * rng.uniform(-10.0, 10.0) if rng.randrange(5) == 0 else rng.uniform(-10.0, 10.0)
        values.append(value)

    weights = [rng.uniform(0.25, 4.0) for _ in range(n)]
    if rng.randrange(4) == 0:
        weights[rng.randrange(n)] = 0.0
    observed = [1] * n
    if rng.randrange(5) == 0:
        for i in rng.sample(range(n), k=min(n, rng.randint(1, 3))):
            observed[i] = 0
    if rng.randrange(4) == 0:
        for i in rng.sample(range(n), k=min(n, rng.randint(1, 2))):
            values[i] = float("nan")

    use_weights = rng.randrange(2) == 0
    use_observed = rng.randrange(2) == 0
    has_valid_record = False
    for i in range(n):
        if use_observed and observed[i] == 0:
            continue
        if not math.isfinite(values[i]):
            continue
        effective_weight = weights[i] if use_weights else 1.0
        if math.isfinite(effective_weight) and effective_weight > 0.0:
            has_valid_record = True
            break
    if not has_valid_record:
        values[0] = rng.gauss(0.0, 1.0)
        weights[0] = rng.uniform(0.5, 2.0)
        observed[0] = 1

    return {
        "label": f"random-{index:03d}-kind-{kind}-n-{n}",
        "values": values,
        "weights": weights if use_weights else None,
        "observed": observed if use_observed else None,
    }


def compare_case(library: ctypes.CDLL, case: dict[str, object]) -> dict[str, object]:
    values = list(case["values"])  # type: ignore[arg-type]
    weights = case.get("weights")
    observed = case.get("observed")
    weights_list = list(weights) if weights is not None else None  # type: ignore[arg-type]
    observed_list = list(observed) if observed is not None else None  # type: ignore[arg-type]

    reference = empirical_likelihood_interval(
        values, weights_list, observed_list, confidence=0.95
    )
    native = call_native(library, values, weights_list, observed_list)

    report: dict[str, object] = {
        "label": case["label"],
        "reference_status": reference.status,
        "native_status": native.status,
        "native_converged": bool(native.converged),
        "native_message": native.message.decode("utf-8", errors="replace"),
    }

    if reference.status == "degenerate_constant":
        ok = (
            native.status == 1
            and native.degenerate == 1
            and native.converged == 1
            and math.isclose(native.lower, reference.lower, rel_tol=1e-12, abs_tol=1e-12)
            and math.isclose(native.upper, reference.upper, rel_tol=1e-12, abs_tol=1e-12)
            and native.valid_count == reference.valid_count
        )
        report["passed"] = ok
        report["max_endpoint_relative_error"] = 0.0 if ok else 1.0
        return report

    errors = {
        "center": relative_error(native.center, reference.center),
        "lower": relative_error(native.lower, reference.lower),
        "upper": relative_error(native.upper, reference.upper),
        "lambda_lower": relative_error(native.lambda_lower, reference.lambda_lower),
        "lambda_upper": relative_error(native.lambda_upper, reference.lambda_upper),
    }
    profile_error = max(
        abs(native.statistic_lower - native.critical_value) / native.critical_value,
        abs(native.statistic_upper - native.critical_value) / native.critical_value,
    )
    report["errors"] = errors
    report["native_profile_relative_error"] = profile_error
    report["counts_match"] = (
        native.valid_count == reference.valid_count
        and native.missing_count == reference.missing_count
        and native.zero_weight_count == reference.zero_weight_count
    )
    report["order_ok"] = native.lower <= native.center <= native.upper
    report["passed"] = (
        native.status == 0
        and native.converged == 1
        and report["counts_match"]
        and report["order_ok"]
        and errors["center"] < 1.0e-12
        and errors["lower"] < 1.0e-12
        and errors["upper"] < 1.0e-12
        and errors["lambda_lower"] < 1.0e-10
        and errors["lambda_upper"] < 1.0e-10
        and profile_error < 1.0e-10
    )
    return report


def main() -> int:
    started = time.time()
    build = run_command(["make", "all"], timeout=180)
    if build.returncode != 0:
        print(build.stdout)
        print(build.stderr, file=sys.stderr)
        return 1

    unit = run_command([str(ROOT / "build" / "test_el")], timeout=120)
    unit_log = unit.stdout + unit.stderr
    (ROOT / "artifacts" / "unit-tests.log").write_text(unit_log, encoding="utf-8")
    if unit.returncode != 0:
        print(unit_log)
        return 1

    library = load_native()
    cases = fixed_cases()
    rng = random.Random(50064)
    cases.extend(random_case(rng, index) for index in range(80))

    comparisons: list[dict[str, object]] = []
    for case in cases:
        try:
            comparison = compare_case(library, case)
        except Exception as exc:  # noqa: BLE001
            comparison = {
                "label": case["label"],
                "passed": False,
                "exception": repr(exc),
            }
        comparisons.append(comparison)

    failed = [item for item in comparisons if not item.get("passed")]
    max_endpoint_error = 0.0
    max_center_error = 0.0
    max_lambda_error = 0.0
    for item in comparisons:
        errors = item.get("errors")
        if isinstance(errors, dict):
            max_center_error = max(max_center_error, float(errors["center"]))
            max_endpoint_error = max(
                max_endpoint_error,
                float(errors["lower"]),
                float(errors["upper"]),
            )
            max_lambda_error = max(
                max_lambda_error,
                float(errors["lambda_lower"]),
                float(errors["lambda_upper"]),
            )

    bench_command = [
        str(ROOT / "build" / "el_bench"),
        "--samples", "240",
        "--n", "2000",
        "--warmup", "20",
        "--json",
        str(ROOT / "artifacts" / "benchmark-report.json"),
    ]
    bench = run_command(bench_command, timeout=180)
    bench_log = bench.stdout + bench.stderr
    (ROOT / "artifacts" / "benchmark-console.log").write_text(bench_log, encoding="utf-8")
    try:
        benchmark = json.loads((ROOT / "artifacts" / "benchmark-report.json").read_text())
    except (OSError, json.JSONDecodeError):
        benchmark = {"passed": False, "console": bench_log}

    memory_command = [
        str(ROOT / "build" / "el_bench"),
        "--samples", "1",
        "--n", "500000",
        "--warmup", "0",
        "--json",
        str(ROOT / "artifacts" / "memory-n500k.json"),
    ]
    memory_run = run_command(memory_command, timeout=180)
    memory_log = memory_run.stdout + memory_run.stderr
    (ROOT / "artifacts" / "memory-probe.log").write_text(memory_log, encoding="utf-8")
    try:
        memory_probe = json.loads((ROOT / "artifacts" / "memory-n500k.json").read_text())
    except (OSError, json.JSONDecodeError):
        memory_probe = {"passed": False, "console": memory_log}
    memory_ratio = float(memory_probe.get("rss_to_input_state_ratio", math.inf))
    memory_gate_ok = math.isfinite(memory_ratio) and memory_ratio <= 2.0
    memory_probe["memory_gate_ratio_limit"] = 2.0
    memory_probe["memory_gate_passed"] = memory_gate_ok

    report = {
        "task": "uid5-0064-empirical-likelihood-interval",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "duration_seconds": time.time() - started,
        "unit_tests_passed": unit.returncode == 0,
        "unit_test_log_tail": "\n".join(unit_log.splitlines()[-8:]),
        "comparison_cases": len(comparisons),
        "comparison_failures": len(failed),
        "max_relative_center_error": max_center_error,
        "max_relative_endpoint_error": max_endpoint_error,
        "max_relative_lambda_error": max_lambda_error,
        "performance": benchmark,
        "memory_probe": memory_probe,
        "passed": (
            not failed
            and unit.returncode == 0
            and bool(benchmark.get("passed"))
            and memory_gate_ok
        ),
        "failures": failed[:20],
        "comparisons": comparisons,
    }
    artifacts_dir = ROOT / "artifacts"
    artifacts_dir.mkdir(exist_ok=True)
    (artifacts_dir / "acceptance-report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"unit tests: {unit_log.strip().splitlines()[-1]}")
    print(
        f"parity cases: {len(comparisons)} failures={len(failed)} "
        f"max endpoint rel err={max_endpoint_error:.3e} "
        f"max center rel err={max_center_error:.3e}"
    )
    print(bench_log.strip())
    print(
        f"memory probe n=500000 rss/input="
        f"{memory_probe.get('rss_to_input_state_ratio'):.4f} "
        f"gate<=2 passed={memory_gate_ok}"
    )
    print(f"report: {artifacts_dir / 'acceptance-report.json'}")
    if failed:
        for item in failed[:10]:
            print("FAILED", json.dumps(item, ensure_ascii=False)[:1200])
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
