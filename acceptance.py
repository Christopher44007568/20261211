"""End-to-end acceptance checks for the competing-risk CIF component.

The script runs the unittest suite, larger differential/property checks, and
the throughput gate. It writes a machine-readable report to
``artifacts/acceptance-report.json``.
"""

from __future__ import annotations
import json
import platform
import random
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from competing_risks import CompetingRiskAccumulator, compute_cif, exact_reference
from competing_risks.benchmark import (
    benchmark_update,
    make_high_cardinality_records,
    make_mixed_records,
)

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
THROUGHPUT_THRESHOLD = 1_500_000


def run_unit_tests() -> dict[str, Any]:
    completed = subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    log_text = completed.stdout + completed.stderr
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    (ARTIFACTS / "unittest.log").write_text(log_text, encoding="utf-8")
    return {
        "returncode": completed.returncode,
        "log": str(ARTIFACTS / "unittest.log"),
        "tail": "\n".join(log_text.splitlines()[-20:]),
        "passed": completed.returncode == 0,
    }


def check_hand_example() -> dict[str, Any]:
    records = [
        (1, "A"), (1, "A"), (1, 0),
        (2, "B"), (2, "B"), (2, "B"),
        (3, 0), (3, 0),
        (4, "A"), (4, 0),
    ]
    report = compute_cif(records)
    expected_a = [0.2, 3 / 7]
    actual_a = [report.curve("A").at(time) for time in (1, 4)]
    expected_overall_final = 27 / 35
    actual_overall_final = report.overall_risk[-1]
    errors: list[str] = []
    for actual, expected in zip(actual_a, expected_a, strict=True):
        if abs(actual - expected) > 1e-14:
            errors.append(f"A value {actual!r} != {expected!r}")
    if abs(actual_overall_final - expected_overall_final) > 1e-14:
        errors.append(f"overall final {actual_overall_final!r} != {expected_overall_final!r}")
    for index in range(len(report.times)):
        type_sum = sum(report.cause_values[cause][index] for cause in report.event_types)
        if type_sum > report.overall_risk[index] + 1e-12:
            errors.append(f"conservation violated at {report.times[index]}")
    return {
        "passed": not errors,
        "errors": errors,
        "actual_a_at_1_and_4": actual_a,
        "actual_b_at_2": report.curve("B").at(2),
        "actual_overall_final": actual_overall_final,
        "expected_overall_final": expected_overall_final,
    }


def check_empty_states() -> dict[str, Any]:
    empty_report = CompetingRiskAccumulator().result()
    zero_curve = empty_report.curve(0)
    missing_curve = empty_report.curve("missing")
    only_zero = compute_cif([(1, 0), (2, None), (3, "")])
    zero_as_cause = CompetingRiskAccumulator(zero_type_policy="cause").update([(1, 0), (2, 0)]).result()

    errors: list[str] = []
    if zero_curve.status not in {"censored_type", "no_data"} or zero_curve.points:
        errors.append(f"zero empty state is not clear: {zero_curve.status}")
    if missing_curve.status != "empty" or missing_curve.values:
        errors.append("missing cause did not return an empty curve")
    if only_zero.event_types or only_zero.censor_count != 3:
        errors.append("default zero/empty types were not treated as censoring")
    if zero_as_cause.curve(0).values != [0.5, 1.0]:
        errors.append("zero_type_policy='cause' did not compute type-zero CIF")
    return {
        "passed": not errors,
        "errors": errors,
        "zero_status": zero_curve.status,
        "missing_status": missing_curve.status,
        "only_zero_censor_count": only_zero.censor_count,
        "zero_as_cause_values": zero_as_cause.curve(0).values,
    }


def check_random_differential_and_properties() -> dict[str, Any]:
    rng = random.Random(50032)
    max_error = 0.0
    conservation_violations = 0
    cases = 100

    for seed in range(cases):
        local_rng = random.Random(20261211 + seed)
        records: list[tuple[int, object]] = []
        for _ in range(local_rng.randint(1, 500)):
            draw = local_rng.random()
            if draw < 0.16:
                kind: object = 0
            elif draw < 0.25:
                kind = local_rng.choice([None, "", "censor", "C"])
            else:
                kind = local_rng.choice(["A", "B", "C", "D"])
            records.append((local_rng.randint(1, 30), kind))

        report = compute_cif(records)
        reference = exact_reference(records)
        if report.times != reference["times"]:
            raise AssertionError(f"time grid mismatch in seed {seed}")
        if report.event_types != reference["causes"]:
            raise AssertionError(f"type order mismatch in seed {seed}")

        for index in range(len(report.times)):
            max_error = max(
                max_error,
                abs(report.overall_risk[index] - reference["overall_risk"][index]),
            )
            type_sum = 0.0
            for cause in report.event_types:
                actual = report.cause_values[cause][index]
                expected = reference["cause_values"][cause][index]
                max_error = max(max_error, abs(actual - expected))
                type_sum += actual
                if not (-1e-12 <= actual <= 1.0 + 1e-12):
                    raise AssertionError(f"curve out of range seed={seed} cause={cause}")
            if type_sum > report.overall_risk[index] + 1e-12:
                conservation_violations += 1

    # Chunk and permutation equivalence on one larger mixed dataset.
    records = [
        (rng.randint(1, 40), rng.choice(["A", "B", "C", "D", 0, None, "", "censor"]))
        for _ in range(2000)
    ]
    expected = compute_cif(records).as_dict()
    chunk_sizes = [37, 101, 250, 512, 1000]
    chunks: list[list[tuple[int, object]]] = []
    start = 0
    for size in chunk_sizes:
        chunks.append(records[start : start + size])
        start += size
    chunks.append(records[start:])
    chunked = CompetingRiskAccumulator().update_chunks(chunks).result().as_dict()
    if chunked != expected:
        raise AssertionError("chunked report differs from one-shot report")

    shuffled = records[:]
    rng.shuffle(shuffled)
    if compute_cif(shuffled).as_dict() != expected:
        raise AssertionError("shuffled report differs from ordered report")

    return {
        "passed": max_error <= 1e-12 and conservation_violations == 0,
        "differential_cases": cases,
        "max_abs_error_vs_exact_rational_reference": max_error,
        "conservation_violations": conservation_violations,
        "chunk_and_order_equivalence": True,
        "tolerance": 1e-12,
    }


def check_throughput() -> dict[str, Any]:
    mixed = benchmark_update(make_mixed_records(2_000_000, seed=320032), rounds=4)
    high_cardinality = benchmark_update(
        make_high_cardinality_records(1_500_000, seed=320033), rounds=3
    )
    result = {
        "threshold_records_per_second": THROUGHPUT_THRESHOLD,
        "mixed_dense_times": mixed,
        "high_cardinality": high_cardinality,
        "passed": bool(
            mixed["passed_median_gate"]
            and high_cardinality["passed_median_gate"]
            and mixed["passed_best_gate"]
            and high_cardinality["passed_best_gate"]
        ),
    }
    return result


def main() -> int:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    started_at = datetime.now(timezone.utc).isoformat()
    report: dict[str, Any] = {
        "started_at": started_at,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "package": "competing-risk-cif",
        "checks": {},
    }

    try:
        unit = run_unit_tests()
        hand = check_hand_example()
        empty = check_empty_states()
        differential = check_random_differential_and_properties()
        throughput = check_throughput()
    except Exception as exc:  # noqa: BLE001 - acceptance must record any failure
        report["ok"] = False
        report["fatal_error"] = f"{type(exc).__name__}: {exc}"
        output = ARTIFACTS / "acceptance-report.json"
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
        print(f"ACCEPTANCE FAILED: {report['fatal_error']}")
        print(f"report: {output}")
        return 1

    checks = {
        "unit_tests": unit,
        "hand_example": hand,
        "empty_states": empty,
        "differential_and_properties": differential,
        "throughput": throughput,
    }
    report["checks"] = checks
    report["ok"] = bool(
        unit["passed"]
        and hand["passed"]
        and empty["passed"]
        and differential["passed"]
        and throughput["passed"]
    )
    report["finished_at"] = datetime.now(timezone.utc).isoformat()
    output = ARTIFACTS / "acceptance-report.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")

    print("Unit tests:", "PASS" if unit["passed"] else "FAIL")
    print("Hand example:", "PASS" if hand["passed"] else "FAIL", hand.get("errors", []))
    print("Empty states:", "PASS" if empty["passed"] else "FAIL", empty.get("errors", []))
    print(
        "Differential:",
        "PASS" if differential["passed"] else "FAIL",
        f"cases={differential['differential_cases']} "
        f"max_error={differential['max_abs_error_vs_exact_rational_reference']:.3e}",
    )
    mixed = throughput["mixed_dense_times"]
    high = throughput["high_cardinality"]
    print(
        "Throughput:",
        "PASS" if throughput["passed"] else "FAIL",
        f"mixed median={mixed['median_records_per_second']:,.0f}/s",
        f"high-cardinality median={high['median_records_per_second']:,.0f}/s",
        f"threshold={THROUGHPUT_THRESHOLD:,.0f}/s",
    )
    print(f"Acceptance report: {output}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
