#!/usr/bin/env python3
"""Deterministic acceptance gate for hard-focus training."""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from hard_focus import (  # noqa: E402
    FocusCase,
    FocusConfig,
    FocalTrainingEngine,
    centralized_reference,
)
from hard_focus.benchmark import run_benchmark  # noqa: E402

ARTIFACTS = ROOT / "artifacts"
REPORT_PATH = ARTIFACTS / "acceptance-report.json"


def relative_error(actual: float, expected: float) -> float:
    if expected == 0.0:
        return abs(actual)
    return abs(actual - expected) / abs(expected)


class AcceptanceGate:
    def __init__(self) -> None:
        self.checks: list[dict[str, Any]] = []
        self.failures: list[str] = []
        self.max_observed_relative_error = 0.0

    def check(self, name: str, condition: bool, detail: Any = "") -> None:
        self.checks.append({"name": name, "passed": bool(condition), "detail": detail})
        if not condition:
            self.failures.append(f"{name}: {detail}")

    def compare_report(
        self,
        name: str,
        actual: Any,
        expected: Any,
        tolerance: float = 1e-6,
    ) -> None:
        objective_error = relative_error(actual.objective, expected.objective)
        self.max_observed_relative_error = max(
            self.max_observed_relative_error,
            objective_error,
        )
        self.check(
            f"{name}-objective",
            objective_error <= tolerance,
            {
                "actual": actual.objective,
                "expected": expected.objective,
                "relative_error": relative_error(actual.objective, expected.objective),
            },
        )
        self.check(
            f"{name}-base-weight",
            relative_error(actual.total_base_weight, expected.total_base_weight) <= tolerance,
            (actual.total_base_weight, expected.total_base_weight),
        )
        self.check(
            f"{name}-effective-weight",
            relative_error(
                actual.total_effective_weight,
                expected.total_effective_weight,
            )
            <= tolerance,
            (actual.total_effective_weight, expected.total_effective_weight),
        )
        self.check(
            f"{name}-unique-count",
            actual.unique_cases == expected.unique_cases,
            (actual.unique_cases, expected.unique_cases),
        )
        self.check(
            f"{name}-duplicate-count",
            actual.duplicate_cases == expected.duplicate_cases,
            (actual.duplicate_cases, expected.duplicate_cases),
        )

        for class_id, (actual_stat, expected_stat) in enumerate(
            zip(actual.class_stats, expected.class_stats)
        ):
            self.check(
                f"{name}-class-{class_id}-state",
                actual_stat.empty == expected_stat.empty
                and actual_stat.unique_cases == expected_stat.unique_cases
                and (
                    actual_stat.alpha == expected_stat.alpha
                    or (
                        actual_stat.alpha is not None
                        and expected_stat.alpha is not None
                        and relative_error(actual_stat.alpha, expected_stat.alpha) <= tolerance
                    )
                ),
                {
                    "actual": {
                        "class_id": actual_stat.class_id,
                        "unique_cases": actual_stat.unique_cases,
                        "alpha": actual_stat.alpha,
                        "empty": actual_stat.empty,
                    },
                    "expected": {
                        "class_id": expected_stat.class_id,
                        "unique_cases": expected_stat.unique_cases,
                        "alpha": expected_stat.alpha,
                        "empty": expected_stat.empty,
                    },
                },
            )

        max_objective_error = max(
            relative_error(actual_value, expected_value)
            for actual_value, expected_value in zip(
                actual.class_objectives,
                expected.class_objectives,
            )
        )
        self.max_observed_relative_error = max(
            self.max_observed_relative_error,
            max_objective_error,
        )
        self.check(
            f"{name}-class-objective-error",
            max_objective_error <= tolerance,
            max_objective_error,
        )

        max_gradient_error = 0.0
        for actual_row, expected_row in zip(actual.class_gradients, expected.class_gradients):
            for actual_value, expected_value in zip(actual_row, expected_row):
                max_gradient_error = max(
                    max_gradient_error,
                    relative_error(actual_value, expected_value),
                )
        max_weight_error = max(
            relative_error(
                actual.total_base_weight,
                expected.total_base_weight,
            ),
            relative_error(
                actual.total_effective_weight,
                expected.total_effective_weight,
            ),
        )
        self.max_observed_relative_error = max(
            self.max_observed_relative_error,
            max_gradient_error,
            max_weight_error,
        )
        self.check(
            f"{name}-class-gradient-error",
            max_gradient_error <= tolerance,
            max_gradient_error,
        )

    def hard_boundaries(self) -> None:
        cases = (
            FocusCase("head-easy", 0, (6.0, -4.0, 0.0, 1.0), 1.0, "node-3"),
            FocusCase("confident-wrong", 1, (-5.0, 1.0, 6.5, 0.0), 1.0, "node-0"),
            FocusCase("tail-singleton", 2, (2.0, 3.0, -5.0, 0.5), 1.75, "node-2"),
            FocusCase("head-second", 0, (4.5, -2.0, 0.5, 0.0), 0.5, "node-1"),
            FocusCase("zero-weight", 0, (1.0, 0.0, -1.0, 0.0), 0.0, "node-1"),
            FocusCase("confident-wrong", 1, (-5.0, 1.0, 6.5, 0.0), 1.0, "node-4"),
        )
        config = FocusConfig()
        engine = FocalTrainingEngine(config)
        reference = centralized_reference(cases, 4, config)
        full = engine.evaluate(cases, 4)
        chunks = engine.evaluate_chunks(cases, 4, [2, 1, 1, 1])
        reordered = engine.evaluate(tuple(reversed(cases)), 4)
        self.compare_report("hard-full", full, reference)
        self.compare_report("hard-chunks", chunks, reference)
        self.compare_report("hard-reordered", reordered, reference)
        self.check("empty-class-retained", reference.class_stats[3].empty is True)
        self.check("long-tail-retained", reference.class_stats[2].unique_cases == 1)
        self.check("duplicate-counted-once", reference.duplicate_cases == 1)
        hard = next(item for item in reference.contributions if item.case_id == "confident-wrong")
        self.check(
            "high-confidence-error-not-filtered",
            hard.true_probability < 0.02 and hard.hard_weight > 0.96,
            (hard.true_probability, hard.hard_weight),
        )

    def randomized_parity(self) -> None:
        rng = random.Random(50080080)
        for case_index in range(28):
            class_count = rng.randint(4, 10)
            case_count = rng.randint(30, 180)
            cases: list[FocusCase] = []
            for index in range(case_count):
                label = min(
                    class_count - 2,
                    int(rng.random() ** rng.uniform(1.5, 3.0) * (class_count - 1)),
                )
                logits = tuple(rng.uniform(-6.0, 6.0) for _ in range(class_count))
                if rng.random() < 0.2:
                    wrong_class = (label + 1 + rng.randrange(class_count - 1)) % class_count
                    mutable_logits = list(logits)
                    mutable_logits[label] -= rng.uniform(3.0, 8.0)
                    mutable_logits[wrong_class] += rng.uniform(3.0, 8.0)
                    logits = tuple(mutable_logits)
                cases.append(
                    FocusCase(
                        f"case-{case_index:02d}-{index:04d}",
                        label,
                        logits,
                        rng.choice((0.0, 0.5, 1.0, 1.0, 1.5, 2.0)),
                        f"node-{rng.randrange(9)}",
                    )
                )
            duplicate_count = rng.randrange(0, 12)
            cases.extend(rng.sample(cases, duplicate_count))
            rng.shuffle(cases)

            config = FocusConfig(
                alpha_beta=rng.choice((0.0, 0.9, 0.99, 0.999, 0.9999)),
                focal_gamma=rng.choice((0.0, 0.5, 1.0, 2.0, 3.0)),
            )
            reference = centralized_reference(cases, class_count, config)
            engine = FocalTrainingEngine(config)
            full = engine.evaluate(cases, class_count, include_contributions=False)

            unique_count = reference.unique_cases
            raw_sizes = [rng.randint(1, 11) for _ in range(rng.randint(2, 8))]
            scale = sum(raw_sizes)
            chunk_sizes = [max(1, size * unique_count // scale) for size in raw_sizes]
            chunk_sizes[-1] += unique_count - sum(chunk_sizes)
            chunks = engine.evaluate_chunks(
                cases,
                class_count,
                chunk_sizes,
                include_contributions=False,
            )
            self.compare_report(f"random-{case_index:02d}-full", full, reference)
            self.compare_report(f"random-{case_index:02d}-chunks", chunks, reference)

    def performance_gate(self) -> None:
        report = run_benchmark(case_count=120_000, class_count=8, repeats=5)
        self.check(
            "throughput-speedup-at-least-1.8x",
            report.speedup >= 1.8,
            report.speedup,
        )
        self.check(
            "temporary-workspace-at-most-15-percent",
            report.temporary_ratio <= 0.15,
            report.temporary_ratio,
        )
        self.check(
            "benchmark-fused-cases-per-second",
            report.fused_cases_per_second
            >= 1.8 * report.baseline_cases_per_second,
            {
                "fused": report.fused_cases_per_second,
                "baseline": report.baseline_cases_per_second,
            },
        )
        return report

    def run(self) -> dict[str, Any]:
        self.hard_boundaries()
        self.randomized_parity()
        benchmark = self.performance_gate()
        return {
            "passed": not self.failures,
            "total_checks": len(self.checks),
            "passed_checks": sum(1 for item in self.checks if item["passed"]),
            "failed_checks": len(self.failures),
            "max_observed_relative_error": self.max_observed_relative_error,
            "failures": self.failures,
            "benchmark": {
                "speedup": benchmark.speedup,
                "fused_cases_per_second": benchmark.fused_cases_per_second,
                "baseline_cases_per_second": benchmark.baseline_cases_per_second,
                "temporary_ratio": benchmark.temporary_ratio,
                "fused_temporary_bytes": benchmark.fused_temporary_bytes,
            },
            "checks": self.checks,
        }


def main() -> int:
    ARTIFACTS.mkdir(exist_ok=True)
    gate = AcceptanceGate()
    report = gate.run()
    REPORT_PATH.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(
        f"{report['passed_checks']}/{report['total_checks']} checks passed; "
        f"speedup={report['benchmark']['speedup']:.6f}; "
        f"temporary_ratio={report['benchmark']['temporary_ratio']:.6f}"
    )
    if report["failed_checks"]:
        for failure in report["failures"][:20]:
            print(f"FAIL {failure}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
