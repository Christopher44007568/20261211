"""Throughput and temporary-workspace benchmark for hard-focus training."""

from __future__ import annotations

import argparse
import gc
import json
import random
import time
import tracemalloc
from dataclasses import asdict, dataclass
from typing import Sequence

from .engine import (
    CaseByCaseBaseline,
    FocusAccumulator,
    FocusPlan,
    FocalTrainingEngine,
    build_plan,
)
from .model import ClassStat, FocusCase, FocusConfig


@dataclass(frozen=True, slots=True)
class BenchmarkReport:
    cases: int
    classes: int
    baseline_seconds: float
    fused_seconds: float
    baseline_cases_per_second: float
    fused_cases_per_second: float
    speedup: float
    logical_case_record_bytes: int
    fused_temporary_bytes: int
    temporary_ratio: float


def synthetic_cases(
    case_count: int,
    class_count: int,
    seed: int = 50080,
) -> tuple[tuple[FocusCase, ...], FocusPlan, FocusConfig]:
    rng = random.Random(seed)
    config = FocusConfig()
    cases: list[FocusCase] = []
    for index in range(case_count):
        label = min(class_count - 2, int(rng.random() ** 2.2 * (class_count - 1)))
        logits = [rng.uniform(-3.5, 3.5) for _ in range(class_count)]
        if rng.random() < 0.18:
            logits[label] -= rng.uniform(3.0, 7.0)
            best_other = max(class_id for class_id in range(class_count) if class_id != label)
            logits[best_other] += rng.uniform(3.0, 7.0)
        cases.append(
            FocusCase(
                case_id=f"case-{index:08d}",
                label=label,
                logits=tuple(logits),
                sample_weight=rng.choice((0.5, 1.0, 1.0, 1.0, 2.0)),
                node_id=f"node-{index % 7}",
            )
        )
    unique = tuple(cases)
    return unique, build_plan(unique, class_count, config), config


def _best_seconds(function, repeats: int) -> float:
    best = float("inf")
    for _ in range(repeats):
        gc.collect()
        started = time.perf_counter()
        function()
        best = min(best, time.perf_counter() - started)
    return best


def _run_fused(
    cases: tuple[FocusCase, ...],
    plan: FocusPlan,
    config: FocusConfig,
    stats: tuple[ClassStat, ...],
    duplicate_cases: int,
):
    accumulator = FocusAccumulator.create(plan, config, False)
    accumulator.add_many(cases)
    return accumulator.finish(len(cases), duplicate_cases, stats)


def run_benchmark(
    case_count: int = 120_000,
    class_count: int = 8,
    repeats: int = 5,
    seed: int = 50080,
) -> BenchmarkReport:
    cases, _, config = synthetic_cases(case_count, class_count, seed)
    engine = FocalTrainingEngine(config)
    baseline = CaseByCaseBaseline(config)
    plan, stats, unique_cases, duplicate_cases = engine.plan_for(cases, class_count)

    baseline_seconds = _best_seconds(
        lambda: baseline.evaluate(cases, class_count),
        repeats,
    )
    fused_seconds = _best_seconds(
        lambda: engine.evaluate(cases, class_count, include_contributions=False),
        repeats,
    )

    baseline_report = baseline.evaluate(cases, class_count)
    fused_report = engine.evaluate(cases, class_count, include_contributions=False)
    if abs(fused_report.objective - baseline_report.objective) > 1e-12 * max(
        1.0,
        abs(baseline_report.objective),
    ):
        raise AssertionError("benchmark implementations disagree")

    gc.collect()
    tracemalloc.start()
    # Identity planning is treated as persistent metadata shared by every
    # processing node.  This gate measures the per-node aggregate workspace
    # added after those global class factors have been planned once.
    _run_fused(unique_cases, plan, config, stats, duplicate_cases)
    _, temporary_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    logical_case_record_bytes = case_count * ((2 * class_count + 5) * 8 + 64)
    return BenchmarkReport(
        cases=case_count,
        classes=class_count,
        baseline_seconds=baseline_seconds,
        fused_seconds=fused_seconds,
        baseline_cases_per_second=case_count / baseline_seconds,
        fused_cases_per_second=case_count / fused_seconds,
        speedup=baseline_seconds / fused_seconds,
        logical_case_record_bytes=logical_case_record_bytes,
        fused_temporary_bytes=temporary_bytes,
        temporary_ratio=temporary_bytes / logical_case_record_bytes,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark hard-focus fused training")
    parser.add_argument("--cases", type=int, default=120_000)
    parser.add_argument("--classes", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=50080)
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--json", dest="json_path", default=None)
    args = parser.parse_args(argv)
    report = run_benchmark(args.cases, args.classes, args.repeats, args.seed)
    payload = json.dumps(asdict(report), indent=2, sort_keys=True)
    if args.json_path:
        with open(args.json_path, "w", encoding="utf-8") as output:
            output.write(payload)
            output.write("\n")
    print(payload)
    if args.strict and (report.speedup < 1.8 or report.temporary_ratio > 0.15):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
