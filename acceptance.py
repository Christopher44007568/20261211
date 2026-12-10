#!/usr/bin/env python3
"""End-to-end acceptance checks for the tolerance-interval package.

The script uses only the Python standard library.  It runs the unittest suite,
cross-checks the public API against an independent whole-sort reference,
exercises CLI files and shards, and enforces the 1,000,000 records/s gate.
"""

from __future__ import annotations

import json
import math
import os
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import unittest
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
ARTIFACTS.mkdir(exist_ok=True)
GATE_RPS = 1_000_000.0

sys.path.insert(0, str(ROOT))

from tolerance_interval import ToleranceAccumulator, tolerance_interval  # noqa: E402
from tolerance_interval.beta import two_sided_rank_confidence  # noqa: E402


def run_unittests() -> tuple[bool, str]:
    process = subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        timeout=120,
    )
    log = process.stdout + "\n" + process.stderr
    (ARTIFACTS / "unit-tests.log").write_text(log, encoding="utf-8")
    return process.returncode == 0, log


def independent_reference(values, coverage_text: str, rule: str):
    ordered = sorted(values)
    n = len(ordered)
    if n == 0:
        return None
    p = Fraction(coverage_text)
    if rule == "symmetric_offsets":
        k = math.floor(((1 - p) * n) / 2)
        k = max(0, min(k, (n - 1) // 2))
        lower_rank = k + 1
        upper_rank = n - k
    else:
        retained = math.ceil(p * n)
        leftover = n - retained
        left = leftover // 2
        right = leftover - left
        lower_rank = left + 1
        upper_rank = n - right
    return {
        "lower": ordered[lower_rank - 1],
        "upper": ordered[upper_rank - 1],
        "lower_rank": lower_rank,
        "upper_rank": upper_rank,
    }


def check_correctness() -> list[dict]:
    checks: list[dict] = []
    rng = random.Random(20261211)
    coverages = ["0.5", "0.75", "0.8", "0.9", "0.95", "0.99", "1"]

    for case_index in range(300):
        n = rng.randint(1, 120)
        coverage = rng.choice(coverages)
        kind = case_index % 5
        if kind == 0:
            values = [rng.randint(0, 6) for _ in range(n)]
        elif kind == 1:
            values = [rng.randint(-10**12, 10**12) for _ in range(n)]
        elif kind == 2:
            values = [rng.random() * 10000 - 5000 for _ in range(n)]
        elif kind == 3:
            values = [float(rng.randint(-100, 100)) for _ in range(n)]
        else:
            values = [rng.choice([-10**300, -1, 0, 1, 10**300, math.inf])
                      for _ in range(n)]

        for rule in ("symmetric_offsets", "central_count"):
            result = tolerance_interval(values, coverage, rank_rule=rule)
            expected = independent_reference(values, coverage, rule)
            assert expected is not None
            assert result.lower == expected["lower"], (
                case_index, coverage, rule, result.lower, expected["lower"]
            )
            assert result.upper == expected["upper"], (
                case_index, coverage, rule, result.upper, expected["upper"]
            )
            assert result.lower_rank == expected["lower_rank"]
            assert result.upper_rank == expected["upper_rank"]
            assert result.lower in values
            assert result.upper in values

            shuffled = values[:]
            random.Random(9000 + case_index).shuffle(shuffled)
            shuffled_result = tolerance_interval(shuffled, coverage, rank_rule=rule)
            assert (
                shuffled_result.lower == result.lower
                and shuffled_result.upper == result.upper
                and shuffled_result.lower_rank == result.lower_rank
                and shuffled_result.upper_rank == result.upper_rank
            )

        checks.append({
            "case": case_index,
            "n": n,
            "coverage": coverage,
            "kind": kind,
            "passed": True,
        })

    edge_cases = [
        ([], "0.95", "empty"),
        ([1], "0.95", "single"),
        ([1, 1, 1], "0.99", "constant"),
        ([7, 7, 7, 8, 8, 9, 9, 9], "0.75", "tie_groups"),
        ([-math.inf, -2, 0, 2, math.inf], "0.95", "infinite_tails"),
    ]
    edge_results = []
    for values, coverage, label in edge_cases:
        result = tolerance_interval(values, coverage)
        edge_results.append({
            "label": label,
            "status": result.status,
            "lower": result.lower,
            "upper": result.upper,
            "lower_rank": result.lower_rank,
            "upper_rank": result.upper_rank,
            "distinct_count": result.distinct_count,
        })
        if label == "empty":
            assert result.status == "empty"
        elif label == "constant":
            assert result.lower == result.upper == 1
        elif label == "tie_groups":
            assert (result.lower, result.upper) == (7, 9)
            assert result.lower_boundary.tie_count == 3
            assert result.upper_boundary.tie_count == 3
        elif label == "infinite_tails":
            assert result.lower == -math.inf and result.upper == math.inf

    merge_values = [rng.randint(0, 20) for _ in range(5000)]
    full = tolerance_interval(merge_values, "0.93")
    accumulator = ToleranceAccumulator("0.93")
    for start in range(0, len(merge_values), 37):
        accumulator.add_many(merge_values[start:start + 37])
    merged = accumulator.result()
    assert merged.to_dict() == full.to_dict()

    confidence_gamma = two_sided_rank_confidence(93, 1, 0.95)
    assert confidence_gamma >= 0.95
    confidence_result = tolerance_interval(
        list(range(1000)), 0.95, confidence=0.95
    )
    assert confidence_result.feasible
    assert confidence_result.achieved_confidence >= 0.95
    ordered = list(range(1000))
    assert confidence_result.lower == ordered[confidence_result.lower_rank - 1]
    assert confidence_result.upper == ordered[confidence_result.upper_rank - 1]

    return [{
        "random_cases": len(checks),
        "rank_policy_evaluations": len(checks) * 2,
        "edge_cases": edge_results,
        "shard_merge_parity": True,
        "exact_confidence_checks": True,
    }]


def run_cli_checks() -> dict:
    with tempfile.TemporaryDirectory(prefix="ti-acceptance-") as temp:
        temp_path = Path(temp)
        jsonl_path = temp_path / "samples.jsonl"
        csv_path = temp_path / "samples.csv"
        report_path = temp_path / "report.json"
        values = [
            10, -3, 10, 0, 7, 7, 100, -100, 7, 2, 2, 10,
            0, 7, 99, 99, 2, 1, 1, 7,
        ]
        jsonl_path.write_text(
            "\n".join(json.dumps({"value": value}) for value in values) + "\n",
            encoding="utf-8",
        )
        csv_path.write_text("value\n" + "\n".join(map(str, values)) + "\n",
                            encoding="utf-8")

        command = [
            sys.executable, "-m", "tolerance_interval.cli", "estimate",
            "--input", str(jsonl_path),
            "--input", str(csv_path),
            "--coverage", "0.875",
            "--output", str(report_path),
        ]
        process = subprocess.run(
            command, cwd=ROOT, text=True, capture_output=True, timeout=60
        )
        if process.returncode != 0:
            raise AssertionError(process.stderr or process.stdout)
        report = json.loads(report_path.read_text(encoding="utf-8"))
        # The two files each contain the same multiset, so combined n is 40.
        body = report["report"]
        assert body["n"] == 40, body["n"]
        expected = tolerance_interval(values * 2, "0.875")
        assert body["lower"] == expected.lower
        assert body["upper"] == expected.upper
        assert body["lower_rank"] == expected.lower_rank
        assert body["upper_rank"] == expected.upper_rank

        empty_path = temp_path / "empty.jsonl"
        empty_path.write_text("", encoding="utf-8")
        empty_process = subprocess.run(
            [sys.executable, "-m", "tolerance_interval.cli", "estimate",
             "--input", str(empty_path)],
            cwd=ROOT, text=True, capture_output=True, timeout=60,
        )
        assert empty_process.returncode == 0
        empty_report = json.loads(empty_process.stdout)["report"]
        assert empty_report["status"] == "empty"

        bench_process = subprocess.run(
            [sys.executable, "-m", "tolerance_interval.cli", "bench",
             "-n", "100000", "-r", "1", "--cardinality", "1000",
             "--output", str(temp_path / "bench.json")],
            cwd=ROOT, text=True, capture_output=True, timeout=120,
        )
        assert bench_process.returncode == 0, bench_process.stderr
        bench_report = json.loads((temp_path / "bench.json").read_text())
        assert bench_report["passed"]

    return {"jsonl_csv_multi_input": True, "empty_cli_status": True,
            "cli_bench_smoke": True}


def run_performance_gate(rounds: int = 5, records: int = 1_000_000) -> dict:
    rng = random.Random(710071)
    data = [rng.random() * 1_000_000.0 for _ in range(records)]
    ingest_rps: list[float] = []
    end_to_end_rps: list[float] = []
    round_details = []

    for round_index in range(rounds):
        accumulator = ToleranceAccumulator(0.95)
        start = time.perf_counter()
        accepted = accumulator.add_many(data)
        ingest_seconds = time.perf_counter() - start

        finalize_start = time.perf_counter()
        result = accumulator.result()
        finalize_seconds = time.perf_counter() - finalize_start

        ingest = accepted / ingest_seconds
        end_to_end = records / (ingest_seconds + finalize_seconds)
        ingest_rps.append(ingest)
        end_to_end_rps.append(end_to_end)
        round_details.append({
            "round": round_index + 1,
            "accepted": accepted,
            "distinct_count": result.distinct_count,
            "ingest_seconds": ingest_seconds,
            "finalize_seconds": finalize_seconds,
            "ingest_rps": ingest,
            "end_to_end_rps": end_to_end,
            "lower_rank": result.lower_rank,
            "upper_rank": result.upper_rank,
        })

    median_ingest = statistics.median(ingest_rps)
    median_end_to_end = statistics.median(end_to_end_rps)
    return {
        "records": records,
        "rounds": rounds,
        "gate_rps": GATE_RPS,
        "median_ingest_rps": median_ingest,
        "minimum_ingest_rps": min(ingest_rps),
        "median_end_to_end_rps": median_end_to_end,
        "passed": median_ingest >= GATE_RPS,
        "rounds_detail": round_details,
        "cpu_count": os.cpu_count(),
    }


def main() -> int:
    started = datetime.now(timezone.utc).isoformat()
    report: dict = {
        "task": "uid5-0071-distribution-free-tolerance-interval",
        "started_at_utc": started,
        "python": sys.version.split()[0],
        "root": str(ROOT),
    }

    unit_ok, unit_log = run_unittests()
    report["unit_tests_passed"] = unit_ok
    report["unit_test_log_tail"] = "\n".join(unit_log.splitlines()[-20:])

    correctness = check_correctness()
    report["correctness"] = correctness
    report["cli"] = run_cli_checks()
    performance = run_performance_gate()
    report["performance"] = performance
    report["passed"] = (
        unit_ok
        and bool(correctness)
        and report["cli"].get("jsonl_csv_multi_input")
        and performance["passed"]
    )
    report["finished_at_utc"] = datetime.now(timezone.utc).isoformat()

    output_path = ARTIFACTS / "acceptance-report.json"
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                          encoding="utf-8")

    print(f"unit tests: {'PASS' if unit_ok else 'FAIL'}")
    print(f"correctness scenarios: {correctness[0]['random_cases']} randomized cases")
    print(f"CLI checks: PASS")
    print(
        "performance median ingest "
        f"{performance['median_ingest_rps']:,.0f} records/s "
        f"(gate {GATE_RPS:,.0f}); "
        f"median end-to-end {performance['median_end_to_end_rps']:,.0f}"
    )
    print(f"report: {output_path}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
