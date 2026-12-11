#!/usr/bin/env python3
"""End-to-end acceptance gate for pair_preference.

The script writes artifacts/acceptance-report.json and exits non-zero when any
correctness or performance gate fails.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
ARTIFACTS.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT))

from pair_preference import EvaluatorConfig, analyze_records, evaluate_records, evaluate_shards, exact_batch_reference
from tests.test_pair_preference import canonical_projection, make_random_records


CHECKS: list[dict[str, Any]] = []


def record_check(name: str, passed: bool, detail: str = "", metrics: dict[str, Any] | None = None) -> None:
    check: dict[str, Any] = {
        "name": name,
        "passed": bool(passed),
        "detail": detail,
    }
    if metrics is not None:
        check["metrics"] = metrics
    CHECKS.append(check)
    print(f"[{'PASS' if passed else 'FAIL'}] {name}")
    if detail and not passed:
        print(detail[:4000])


def run_command(cmd: list[str], timeout: int = 300) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def check_compile_and_units() -> None:
    started = time.perf_counter()
    compile_result = run_command(
        [sys.executable, "-m", "compileall", "-q", "pair_preference", "tests", "acceptance.py", "examples"],
        timeout=120,
    )
    record_check(
        "python bytecode compilation",
        compile_result.returncode == 0,
        compile_result.stderr[-3000:],
        {"seconds": round(time.perf_counter() - started, 3)},
    )

    started = time.perf_counter()
    unit_result = run_command(
        [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
        timeout=180,
    )
    output = unit_result.stdout + unit_result.stderr
    (ARTIFACTS / "unit-tests-acceptance.log").write_text(output, encoding="utf-8")
    record_check(
        "unittest suite",
        unit_result.returncode == 0,
        f"log=artifacts/unit-tests-acceptance.log\n{output[-4000:]}",
        {"seconds": round(time.perf_counter() - started, 3)},
    )


def check_special_states() -> None:
    try:
        empty = evaluate_records([])
        assert empty.status == "empty" and empty.pairs == []

        ties = evaluate_records(
            [
                {"vote_id": "t1", "left_model": "a", "right_model": "b", "outcome": "tie"},
                {"vote_id": "t2", "left_model": "b", "right_model": "a", "outcome": "tie"},
            ]
        )
        assert ties.status == "all_ties"
        assert ties.pairs[0]["status"] == "tie_only"
        assert ties.pairs[0]["ties"] == 2
        assert ties.pairs[0]["low_win_rate_ci"]["lower"] == 0.0

        duplicates = evaluate_records(
            [
                {"vote_id": "d1", "left_model": "a", "right_model": "b", "outcome": "left"},
                {"vote_id": "d1", "left_model": "a", "right_model": "b", "outcome": "left"},
                {"vote_id": "d2", "left_model": "a", "right_model": "b", "outcome": "tie"},
            ]
        )
        assert duplicates.diagnostics["duplicate_votes"] == 1
        assert duplicates.diagnostics["valid_ballots"] == 2
        assert duplicates.pairs[0]["low_wins"] == 1
        assert duplicates.pairs[0]["ties"] == 1

        missing = evaluate_records(
            [
                {"vote_id": "m1", "left_model": "a", "right_model": None, "outcome": "left"},
                {"vote_id": "m2", "left_model": "a", "right_model": "", "outcome": None},
            ]
        )
        assert missing.status == "all_missing_one_side"
        assert missing.diagnostics["missing_one_side"] == 2
        assert missing.diagnostics["tie_ballots"] == 0
        assert missing.pairs == [] and missing.ranking == []
        assert "NaN" not in missing.to_json() and "Infinity" not in missing.to_json()

        record_check(
            "distinguishable finite states for empty, ties, duplicates, and missing sides",
            True,
            "Status codes and counts preserve tie, duplicate, and exactly-one-side missing cases.",
            {
                "empty_status": empty.status,
                "tie_status": ties.status,
                "duplicate_count": duplicates.diagnostics["duplicate_votes"],
                "missing_status": missing.status,
            },
        )
    except Exception:
        record_check("distinguishable finite states", False, traceback.format_exc())


def check_order_shards_and_replay() -> None:
    try:
        records = make_random_records(5067, 17)
        whole = evaluate_records(records)
        shards = [records[index::4] for index in range(4)]
        shuffled_order = [shards[3], shards[0], shards[2], shards[1]]
        sharded = evaluate_shards(shuffled_order)
        assert canonical_projection(sharded.to_dict())["pairs"] == canonical_projection(whole.to_dict())["pairs"]
        assert canonical_projection(sharded.to_dict())["ranking"] == canonical_projection(whole.to_dict())["ranking"]

        base_swap_records = [
            {"vote_id": "s1", "left_model": "m1", "right_model": "m2", "outcome": "m1"},
            {"vote_id": "s2", "left_model": "m2", "right_model": "m1", "outcome": "m1"},
            {"vote_id": "s3", "left_model": "m1", "right_model": "m3", "outcome": "left"},
            {"vote_id": "s4", "left_model": "m3", "right_model": "m1", "outcome": "right"},
        ]
        swapped = []
        for record in base_swap_records:
            item = dict(record)
            item["left_model"], item["right_model"] = record["right_model"], record["left_model"]
            if item["outcome"] == "left":
                item["outcome"] = "right"
            elif item["outcome"] == "right":
                item["outcome"] = "left"
            swapped.append(item)
        # The four-row fixture includes both orientations; compare the complete
        # fixture against its exact slot-exchanged transform.
        original_fixture = evaluate_records(base_swap_records)
        swapped_report = evaluate_records(swapped)
        assert canonical_projection(swapped_report.to_dict())["pairs"] == canonical_projection(original_fixture.to_dict())["pairs"]
        assert canonical_projection(swapped_report.to_dict())["ranking"] == canonical_projection(original_fixture.to_dict())["ranking"]

        minimal_original = evaluate_records(
            [
                {"vote_id": "s1", "left_model": "m1", "right_model": "m2", "outcome": "m1"},
                {"vote_id": "s3", "left_model": "m1", "right_model": "m3", "outcome": "left"},
            ]
        )
        minimal_swapped = evaluate_records(
            [
                {"vote_id": "s1", "left_model": "m2", "right_model": "m1", "outcome": "m1"},
                {"vote_id": "s3", "left_model": "m3", "right_model": "m1", "outcome": "right"},
            ]
        )
        assert canonical_projection(minimal_swapped.to_dict())["pairs"] == canonical_projection(minimal_original.to_dict())["pairs"]

        rerun = evaluate_records(list(reversed(records)))
        assert rerun.to_json(sort_keys=True) == whole.to_json(sort_keys=True)
        record_check(
            "presentation-order, shard-order, and rerun invariance",
            True,
            "Canonical pair keys map swapped slots to the same model identity; shard merge is commutative.",
            {"records": len(records), "shards": len(shards)},
        )
    except Exception:
        record_check("order and shard invariance", False, traceback.format_exc())


def check_decimal_parity() -> None:
    config = EvaluatorConfig(confidence=0.95)
    mismatch: list[str] = []
    case_count = 80
    for case in range(case_count):
        records = make_random_records(20261211, 100 + case)
        actual = evaluate_records(records, config).to_dict()
        reference = exact_batch_reference(records, config)
        actual_pairs = {(p["model_low"], p["model_high"]): p for p in actual["pairs"]}
        if list(actual["ranking"]) and [x["model_id"] for x in actual["ranking"]] != [
            x["model_id"] for x in reference["ranking"]
        ]:
            mismatch.append(f"case {case}: ranking order")
            continue
        for expected in reference["pairs"]:
            actual_pair = actual_pairs.get((expected["model_low"], expected["model_high"]))
            if actual_pair is None:
                mismatch.append(f"case {case}: missing pair {expected['model_low']},{expected['model_high']}")
                continue
            for field in ("low_wins", "high_wins", "ties", "total"):
                if actual_pair[field] != expected[field]:
                    mismatch.append(f"case {case}: {field}")
            for field in ("low_win_rate", "high_win_rate", "low_win_rate_ci", "high_win_rate_ci"):
                if field.endswith("_ci"):
                    if abs(actual_pair[field]["lower"] - expected[field]["lower"]) > 1e-12:
                        mismatch.append(f"case {case}: {field.lower}")
                elif actual_pair[field] is None or expected[field] is None:
                    if actual_pair[field] != expected[field]:
                        mismatch.append(f"case {case}: {field} is None mismatch")
                elif abs(actual_pair[field] - expected[field]) > 1e-12:
                    mismatch.append(f"case {case}: {field}={actual_pair[field]} ref={expected[field]}")

    record_check(
        f"{case_count} randomized batches match 60-digit Decimal reference",
        not mismatch,
        "; ".join(mismatch[:20]),
        {"cases": case_count, "tolerance": 1e-12},
    )


def check_state_boundary() -> None:
    try:
        model_count = 512
        records = []

        def canonical_pair(index: int) -> tuple[str, str]:
            left = index % model_count
            right = (index * 11 + 17) % model_count
            if right == left:
                right = (right + 1) % model_count
            return tuple(sorted((f"m{left}", f"m{right}")))  # type: ignore[return-value]

        for index in range(60_000):
            left = index % model_count
            right = (index * 11 + 17) % model_count
            if right == left:
                right = (right + 1) % model_count
            records.append(
                {
                    "vote_id": f"growth-{index}",
                    "left_model": f"m{left}",
                    "right_model": f"m{right}",
                    "outcome": "tie" if index % 11 == 0 else f"m{left}",
                }
            )
        result = analyze_records(records * 4)
        expected_pairs = {canonical_pair(index) for index in range(60_000)}
        passed = (
            result.accumulator.active_pair_count == len(expected_pairs)
            and result.diagnostics.records_seen == 240_000
            and result.diagnostics.valid_ballots == 60_000
            and result.diagnostics.duplicate_votes == 180_000
        )
        record_check(
            "aggregation state is one block per active canonical pair",
            passed,
            f"pairs={result.accumulator.active_pair_count}, expected={len(expected_pairs)}",
            {
                "active_model_pairs": result.accumulator.active_pair_count,
                "records_seen": result.diagnostics.records_seen,
                "unique_valid_ballots": result.diagnostics.valid_ballots,
                "duplicate_votes": result.diagnostics.duplicate_votes,
            },
        )
    except Exception:
        record_check("state boundary", False, traceback.format_exc())


def check_performance_gate() -> dict[str, Any] | None:
    benchmark_path = ARTIFACTS / "benchmark-report.json"
    command = [
        sys.executable,
        "-m",
        "pair_preference.benchmark",
        "--records",
        "2000000",
        "--models",
        "64",
        "--duplicate-ratio",
        "0.10",
        "--repeats",
        "7",
        "--target",
        "2000000",
        "--output",
        str(benchmark_path),
    ]
    started = time.perf_counter()
    result = run_command(command, timeout=300)
    elapsed = time.perf_counter() - started
    if not benchmark_path.exists():
        record_check(
            "2,000,000 comparisons/s median performance gate",
            False,
            (result.stdout + result.stderr)[-4000:],
            {"seconds": round(elapsed, 3)},
        )
        return None

    benchmark = json.loads(benchmark_path.read_text(encoding="utf-8"))
    median_rate = float(benchmark["median_ingest_rate_per_second"])
    passed = result.returncode == 0 and benchmark.get("passed") is True and median_rate >= 2_000_000
    record_check(
        "2,000,000 comparisons/s median performance gate",
        passed,
        (result.stdout + result.stderr)[-2000:] if not passed else "",
        {
            "median_ingest_rate_per_second": median_rate,
            "rates_per_second": benchmark["ingest_rates_per_second"],
            "median_end_to_end_rate_per_second": benchmark["median_end_to_end_rate_per_second"],
            "active_pairs": benchmark["active_pair_counts"][-1],
            "duplicate_votes": benchmark["duplicate_votes"],
            "peak_rss_mib": benchmark["peak_rss_mib"],
            "benchmark_seconds": round(elapsed, 3),
        },
    )
    return benchmark


def main() -> int:
    check_compile_and_units()
    check_special_states()
    check_order_shards_and_replay()
    check_decimal_parity()
    check_state_boundary()
    benchmark = check_performance_gate()

    passed_count = sum(1 for check in CHECKS if check["passed"])
    failed_count = len(CHECKS) - passed_count
    report = {
        "tool": "pair_preference.acceptance",
        "passed": failed_count == 0,
        "check_count": len(CHECKS),
        "passed_count": passed_count,
        "failed_count": failed_count,
        "checks": CHECKS,
        "benchmark": benchmark,
        "generated_with": {"python": sys.version.split()[0], "platform": sys.platform},
    }
    (ARTIFACTS / "acceptance-report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"\nAcceptance: {passed_count}/{len(CHECKS)} checks passed")
    print(f"Report: {ARTIFACTS / 'acceptance-report.json'}")
    return 0 if failed_count == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
