#!/usr/bin/env python3
"""End-to-end acceptance gate for the NDCG/HitRate aggregation project."""

from __future__ import annotations

import json
import platform
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
ARTIFACTS.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT))

from ranking_metrics import RankingAggregator, RankingConfig, evaluate_records  # noqa: E402
from ranking_metrics.native import LIBRARY_PATH, load_native_library  # noqa: E402
from ranking_metrics.reference import exact_evaluate_users  # noqa: E402


CHECKS: list[dict[str, object]] = []


def record_check(name: str, passed: bool, detail: str = "", metrics: object | None = None) -> None:
    check: dict[str, object] = {"name": name, "passed": bool(passed), "detail": detail}
    if metrics is not None:
        check["metrics"] = metrics
    CHECKS.append(check)
    print(f"[{'PASS' if passed else 'FAIL'}] {name}")
    if detail and not passed:
        print(detail[:2000])


def run_command(cmd: list[str], timeout: int = 180) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def check_build() -> bool:
    started = time.perf_counter()
    result = run_command(["bash", str(ROOT / "build.sh")], timeout=180)
    elapsed = time.perf_counter() - started
    output = result.stdout + result.stderr
    native_bench = ROOT / "build" / "ranking_native_bench"
    passed = result.returncode == 0 and LIBRARY_PATH.exists() and native_bench.exists()
    record_check(
        "C++17 native kernel build",
        passed,
        output[-3000:],
        {"seconds": round(elapsed, 3), "library": str(LIBRARY_PATH.relative_to(ROOT))},
    )
    return passed


def check_unit_tests() -> None:
    started = time.perf_counter()
    result = run_command(
        [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
        timeout=180,
    )
    elapsed = time.perf_counter() - started
    output = result.stdout + result.stderr
    log_path = ARTIFACTS / "unittest-acceptance.log"
    log_path.write_text(output, encoding="utf-8")
    record_check(
        "unittest suite including randomized and native parity",
        result.returncode == 0,
        f"log={log_path.relative_to(ROOT)}\n{output[-4000:]}",
        {"seconds": round(elapsed, 3), "log": str(log_path.relative_to(ROOT))},
    )


def check_deterministic_contract() -> None:
    try:
        records = [
            ("u1", "a", 0.9, 1),
            ("u1", "b", 0.8, 0),
            ("u1", "c", 0.7, 1),
            ("u1", "a", 0.9, 1),
            ("tie", "z", 1.0, 1),
            ("tie", "y", 1.0, 0),
            ("tie", "x", 1.0, 1),
            ("missing", "unlabeled-high", 2.0, None),
            ("missing", "labeled-low", 1.0, 1),
        ]
        records.extend(
            ("tail", f"zero-{index:02d}", 1.0 - index * 0.001, 0)
            for index in range(49)
        )
        records.append(("tail", "tail-relevant", 0.0, 2))

        report = evaluate_records(records, empty_users=["empty"], include_ranking=True)
        u1 = report.user_metrics["u1"]
        tie = report.user_metrics["tie"]
        tail = report.user_metrics["tail"]
        missing = report.user_metrics["missing"]

        assertions = [
            u1.unique_candidate_count == 3 and u1.duplicate_observations == 1,
            [item.candidate_id for item in u1.ranked_candidates] == ["a", "b", "c"],
            [item.candidate_id for item in tie.ranked_candidates] == ["x", "y", "z"],
            missing.ranked_candidates[0].candidate_id == "unlabeled-high",
            missing.ranked_candidates[0].relevance is None,
            tail.ranked_candidates[-1].candidate_id == "tail-relevant",
            tail.ndcg is not None and tail.ndcg > 0.15,
            report.user_metrics["empty"].effective is True,
            abs(report.mean_ndcg - sum(
                metric.ndcg for metric in report.user_metrics.values() if metric.ndcg is not None
            ) / report.effective_user_count) < 1e-15,
        ]
        if not all(assertions):
            raise AssertionError(f"contract assertions failed: {assertions}")

        reference = exact_evaluate_users(
            {
                "u1": [("a", 0.9, 1), ("b", 0.8, 0), ("c", 0.7, 1), ("a", 0.9, 1)],
                "tie": [("z", 1.0, 1), ("y", 1.0, 0), ("x", 1.0, 1)],
                "missing": [("unlabeled-high", 2.0, None), ("labeled-low", 1.0, 1)],
                "tail": [(f"zero-{i}", 1.0 - i * 0.001, 0) for i in range(49)]
                + [("tail-relevant", 0.0, 2)],
                "empty": [],
            },
            include_empty_users=True,
        )
        for user_id, metric in reference["user_metrics"].items():
            actual = report.user_metrics[user_id]
            if abs((actual.ndcg or 0.0) - (metric["ndcg"] or 0.0)) > 1e-12:
                raise AssertionError(f"NDCG mismatch for {user_id}")
            if abs((actual.hit_rate or 0.0) - metric["hit_rate"]) > 1e-12:
                raise AssertionError(f"HitRate mismatch for {user_id}")

        record_check(
            "edge-case contract and exact reference parity",
            True,
            "empty user, duplicate identity, equal-score ID tie break, missing relevance, "
            "and full-list tail relevance all match the direct reference.",
            {
                "u1_ndcg": u1.ndcg,
                "tie_ndcg": tie.ndcg,
                "missing_ndcg": missing.ndcg,
                "tail_ndcg": tail.ndcg,
                "global_mean_ndcg": report.mean_ndcg,
                "global_mean_hit_rate": report.mean_hit_rate,
            },
        )
    except Exception:
        record_check("edge-case contract and exact reference parity", False, traceback.format_exc())


def check_state_growth_and_replay() -> None:
    try:
        base = [
            (user_id, candidate_index, 0.5 + candidate_index * 0.001, 1 if candidate_index % 3 == 0 else 0)
            for user_id in range(1000)
            for candidate_index in range(100)
        ]
        aggregator = RankingAggregator(RankingConfig())
        aggregator.add_many(base)
        for _ in range(5):
            aggregator.add_many(base)  # Repeated user submissions.
        report = aggregator.finalize()

        passed = (
            aggregator.user_count == 1000
            and aggregator.unique_candidate_count == 100_000
            and report.total_observations == 600_000
            and report.duplicate_observations == 500_000
            and report.unique_candidates == 100_000
        )
        record_check(
            "state grows only with active user/candidate identities",
            passed,
            "Six copies of 100,000 observations collapse to 100,000 candidate identities.",
            {
                "active_users": aggregator.user_count,
                "unique_candidates": aggregator.unique_candidate_count,
                "total_observations": report.total_observations,
                "duplicate_observations": report.duplicate_observations,
            },
        )
    except Exception:
        record_check("state grows only with active user/candidate identities", False, traceback.format_exc())


def check_native_parity() -> None:
    try:
        if not LIBRARY_PATH.exists():
            raise FileNotFoundError(LIBRARY_PATH)
        library = load_native_library()
        records = [
            ("u", "a", 0.9, 1),
            ("u", "b", 0.8, 0),
            ("u", "a", 0.9, 1),
            ("t", "z", 1.0, 1),
            ("t", "x", 1.0, 1),
            ("m", "missing", 0.2, None),
        ]
        python_report = evaluate_records(records)
        from ranking_metrics.native import NativeRankingAggregator

        native = NativeRankingAggregator(library=library)
        try:
            native.add_many(records)
            native_report = native.finalize()
        finally:
            native.close()

        passed = (
            abs(native_report["mean_ndcg"] - python_report.mean_ndcg) < 1e-12
            and native_report["unique_candidates"] == python_report.unique_candidates
            and native_report["duplicate_observations"] == python_report.duplicate_observations
        )
        record_check(
            "C++ kernel parity with Python exact implementation",
            passed,
            f"python_mean_ndcg={python_report.mean_ndcg!r}, native_mean_ndcg={native_report['mean_ndcg']!r}",
        )
    except Exception:
        record_check("C++ kernel parity with Python exact implementation", False, traceback.format_exc())


def check_throughput() -> None:
    bench_binary = ROOT / "build" / "ranking_native_bench"
    output_path = ARTIFACTS / "native-benchmark.json"
    try:
        if not bench_binary.exists():
            raise FileNotFoundError(bench_binary)
        result = run_command(
            [
                str(bench_binary),
                "--candidates",
                "1000000",
                "--users",
                "20000",
                "--rounds",
                "7",
                "--output",
                str(output_path),
            ],
            timeout=180,
        )
        if result.returncode != 0 or not output_path.exists():
            raise RuntimeError((result.stdout + result.stderr)[-3000:])
        metrics = json.loads(output_path.read_text(encoding="utf-8"))
        median_rate = float(metrics["median_end_to_end_per_second"])
        passed = bool(metrics.get("passed")) and median_rate >= 1_000_000
        record_check(
            "aggregation throughput >= 1,000,000 candidates/s",
            passed,
            "C++17 kernel, 1,000,000 shuffled candidates across 20,000 users, "
            "timing includes identity dedupe, canonical sorting, NDCG/HitRate and JSON settlement.",
            metrics,
        )
    except Exception:
        record_check("aggregation throughput >= 1,000,000 candidates/s", False, traceback.format_exc())


def main() -> int:
    started = datetime.now(timezone.utc).isoformat()
    print(f"ranking_metrics acceptance started at {started}")

    check_build()
    check_unit_tests()
    check_deterministic_contract()
    check_state_growth_and_replay()
    check_native_parity()
    check_throughput()

    finished = datetime.now(timezone.utc).isoformat()
    passed = all(bool(check["passed"]) for check in CHECKS)
    report = {
        "tool": "ranking_metrics.acceptance",
        "started_at_utc": started,
        "finished_at_utc": finished,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cwd": str(ROOT),
        "passed": passed,
        "check_count": len(CHECKS),
        "passed_check_count": sum(1 for check in CHECKS if check["passed"]),
        "checks": CHECKS,
    }
    report_path = ARTIFACTS / "acceptance-report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n{report['passed_check_count']}/{report['check_count']} checks passed")
    print(f"report written to {report_path}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
