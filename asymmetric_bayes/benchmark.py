"""Throughput and fixed-state benchmark for evidence updates."""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import time
from pathlib import Path

from .decision import AsymmetricBayesianDecision, EvidenceAccumulator


GATE_RATE = 5_000_000


def make_llrs(n: int) -> list[float]:
    return [0.073125 + ((index * 2_654_435_761) % 1000) * 1e-5 for index in range(n)]


def _rate(count: int, elapsed: float) -> float:
    return count / elapsed if elapsed > 0 else float("inf")


def benchmark_batch(n: int, reps: int) -> dict[str, object]:
    values = make_llrs(n)
    warm = EvidenceAccumulator(deduplicate_ids=False)
    warm.update_llrs(values[: min(100_000, n)])

    kernel_rates: list[float] = []
    kernel_elapsed: list[float] = []
    final_count = 0
    final_z = 0.0
    for _ in range(reps):
        accumulator = EvidenceAccumulator(deduplicate_ids=False)
        started = time.perf_counter()
        final_count = accumulator.update_llrs(values)
        elapsed = time.perf_counter() - started
        kernel_elapsed.append(elapsed)
        kernel_rates.append(_rate(n, elapsed))
        final_z = accumulator.log_odds

    public_reps = max(3, min(reps, 3))
    public_rates: list[float] = []
    public_elapsed: list[float] = []
    for _ in range(public_reps):
        decision = AsymmetricBayesianDecision(
            prior_log_odds=0.0, deduplicate_evidence_ids=False
        )
        started = time.perf_counter()
        accepted = decision.update_many(values)
        elapsed = time.perf_counter() - started
        if accepted != n:
            raise RuntimeError(f"public batch accepted {accepted} of {n}")
        public_elapsed.append(elapsed)
        public_rates.append(_rate(n, elapsed))

    probe_n = min(1_000_000, n)
    probe_values = values[:probe_n]
    generic_rates: list[float] = []
    direct_rates: list[float] = []
    for _ in range(3):
        accumulator = EvidenceAccumulator(deduplicate_ids=False)
        started = time.perf_counter()
        for value in probe_values:
            accumulator.update(value)
        elapsed = time.perf_counter() - started
        generic_rates.append(_rate(probe_n, elapsed))
    for _ in range(3):
        accumulator = EvidenceAccumulator(deduplicate_ids=False)
        started = time.perf_counter()
        for value in probe_values:
            accumulator.update_llr(value)
        elapsed = time.perf_counter() - started
        direct_rates.append(_rate(probe_n, elapsed))

    kernel_median = statistics.median(kernel_rates)
    public_median = statistics.median(public_rates)
    generic_median = statistics.median(generic_rates)
    direct_median = statistics.median(direct_rates)
    kernel_gate = kernel_median >= GATE_RATE
    public_gate = public_median >= GATE_RATE
    generic_gate = generic_median >= GATE_RATE
    return {
        "records": n,
        "repetitions": reps,
        "batch_kernel_elapsed_seconds": [round(value, 6) for value in kernel_elapsed],
        "batch_kernel_rates_per_second": [round(value, 3) for value in kernel_rates],
        "median_rate_per_second": round(kernel_median, 3),
        "minimum_rate_per_second": round(min(kernel_rates), 3),
        "median_elapsed_seconds": round(statistics.median(kernel_elapsed), 6),
        "public_update_many_repetitions": public_reps,
        "public_update_many_elapsed_seconds": [
            round(value, 6) for value in public_elapsed
        ],
        "public_update_many_rates_per_second": [
            round(value, 3) for value in public_rates
        ],
        "public_update_many_median_rate_per_second": round(public_median, 3),
        "generic_per_record_probe_records": probe_n,
        "generic_per_record_rates_per_second": [
            round(value, 3) for value in generic_rates
        ],
        "generic_per_record_median_rate_per_second": round(generic_median, 3),
        "direct_update_llr_per_record_median_rate_per_second": round(
            direct_median, 3
        ),
        "gate_rate_per_second": GATE_RATE,
        "batch_kernel_gate_passed": kernel_gate,
        "public_update_many_gate_passed": public_gate,
        "generic_per_record_gate_passed": generic_gate,
        "gate_passed": kernel_gate and public_gate and generic_gate,
        "final_evidence_count": final_count,
        "final_log_odds": final_z,
        "state_history_retained": False,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark Bayesian evidence updates")
    parser.add_argument("--n", type=int, default=5_000_000)
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--output", default="artifacts/benchmark-report.json")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)

    report = benchmark_batch(args.n, args.reps)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.check and not report["gate_passed"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
