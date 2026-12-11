"""Throughput benchmark for the fixed-state update path."""

from __future__ import annotations

import json
import platform
import statistics
import time
from pathlib import Path
from typing import Any

from .tracker import BayesFactorTracker


def _time_public_updates(n: int) -> tuple[float, BayesFactorTracker]:
    tracker = BayesFactorTracker(prior_scale="1")
    start = time.perf_counter()
    for index in range(n):
        # Canonical integer group and binary outcome; this exercises the public
        # normalization and validation path rather than a private C kernel.
        tracker.update(index & 1, index & 1)
    elapsed = time.perf_counter() - start
    return elapsed, tracker


def _time_direct_index_updates(n: int) -> float:
    tracker = BayesFactorTracker(prior_scale="1")
    start = time.perf_counter()
    for index in range(n):
        tracker.update_index(index & 1, index & 1)
    return time.perf_counter() - start


def run_benchmark(
    n: int = 1_000_000,
    repetitions: int = 5,
    gate_rate_per_second: float = 1_000_000,
    output: str | Path | None = None,
) -> dict[str, Any]:
    """Run repeated update benchmarks and optionally write a JSON report."""

    warmup_tracker = BayesFactorTracker(prior_scale="1")
    for index in range(10_000):
        warmup_tracker.update(index & 1, index & 1)

    public_elapsed: list[float] = []
    public_rates: list[float] = []
    final_tracker: BayesFactorTracker | None = None
    for _ in range(repetitions):
        elapsed, tracker = _time_public_updates(n)
        public_elapsed.append(elapsed)
        public_rates.append(n / elapsed)
        final_tracker = tracker

    direct_elapsed = [_time_direct_index_updates(n) for _ in range(max(3, repetitions))]
    direct_rates = [n / elapsed for elapsed in direct_elapsed]

    median_public = statistics.median(public_rates)
    median_direct = statistics.median(direct_rates)
    report: dict[str, Any] = {
        "records": n,
        "repetitions": repetitions,
        "public_update_elapsed_seconds": public_elapsed,
        "public_update_rates_per_second": public_rates,
        "public_update_median_rate_per_second": median_public,
        "public_update_min_rate_per_second": min(public_rates),
        "direct_index_update_elapsed_seconds": direct_elapsed,
        "direct_index_update_rates_per_second": direct_rates,
        "direct_index_update_median_rate_per_second": median_direct,
        "gate_rate_per_second": gate_rate_per_second,
        "gate_passed": median_public >= gate_rate_per_second,
        "final_counts": final_tracker.state.to_dict() if final_tracker else None,
        "state_history_retained": False,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": __import__("os").cpu_count(),
    }

    if output is not None:
        path = Path(output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Benchmark Bayes factor evidence updates")
    parser.add_argument("--n", type=int, default=1_000_000)
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--gate", type=float, default=1_000_000)
    parser.add_argument("--output", default="artifacts/benchmark-report.json")
    args = parser.parse_args(argv)
    report = run_benchmark(args.n, args.reps, args.gate, args.output)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(
        f"Median public update rate: {report['public_update_median_rate_per_second']:.0f}/s "
        f"(gate {args.gate:.0f}/s): {'PASS' if report['gate_passed'] else 'FAIL'}"
    )
    return 0 if report["gate_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
