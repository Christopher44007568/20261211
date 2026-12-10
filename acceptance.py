#!/usr/bin/env python3
"""Independent acceptance gate for Huber-one.

Run with ``python3 acceptance.py``. It builds nothing itself beyond importing
the package (the native binding builds the C++ library on first import), runs
a deterministic parity matrix against huber.reference, checks the prompt's
hard scenarios, and measures the public Python API throughput.
"""

from __future__ import annotations

import json
import math
import os
import platform
import random
import resource
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from huber import fit, fit_shards, reference_fit, native_version  # noqa: E402
from huber.benchmark import run_benchmark  # noqa: E402
from huber._native import HuberResultStruct, HuberOptionsStruct  # noqa: E402
import ctypes  # noqa: E402

ARTIFACTS = ROOT / "artifacts"
REPORT_PATH = ARTIFACTS / "acceptance-report.json"


class Acceptance:
    def __init__(self) -> None:
        self.checks: list[dict[str, object]] = []
        self.failures: list[str] = []

    def check(self, name: str, condition: bool, detail: object = "") -> None:
        record = {"name": name, "passed": bool(condition), "detail": detail}
        self.checks.append(record)
        if not condition:
            self.failures.append(f"{name}: {detail}")

    def close(self, actual: float, expected: float, tolerance: float = 2e-9) -> bool:
        if not math.isfinite(actual) or not math.isfinite(expected):
            return actual == expected
        return abs(actual - expected) <= tolerance * max(
            1.0, abs(actual), abs(expected)
        )

    def compare_result(self, native, reference, tolerance: float = 2e-9) -> list[str]:
        mismatches = []
        for field in (
            "location",
            "scale",
            "mad_scale",
            "fallback_scale",
            "objective_sum",
            "objective_mean",
            "robust_se",
            "interval_low",
            "interval_high",
            "center_quantile",
        ):
            actual = getattr(native, field)
            expected = getattr(reference, field)
            if not self.close(actual, expected, tolerance):
                mismatches.append(
                    f"{field} native={actual!r} reference={expected!r}"
                )
        if native.converged != reference.converged:
            mismatches.append(
                f"converged native={native.converged} reference={reference.converged}"
            )
        return mismatches

    def parity_matrix(self) -> None:
        rng = random.Random(50074)
        for case_index in range(240):
            size = rng.randint(1, 220)
            contamination_rate = rng.uniform(0.0, 0.45)
            values = []
            for _ in range(size):
                if rng.random() < contamination_rate:
                    values.append(rng.choice([-1000.0, -75.0, 60.0, 1000.0]))
                else:
                    values.append(
                        rng.gauss(rng.uniform(-4.0, 4.0), rng.uniform(0.2, 4.0))
                    )
            weights = None
            if rng.random() < 0.85:
                weights = [
                    rng.choice([0.0, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0])
                    for _ in range(size)
                ]
                if all(weight == 0.0 for weight in weights):
                    weights[0] = 1.0
            kwargs = {
                "tuning": rng.choice([1.0, 1.345, 1.8, 2.5]),
                "confidence": rng.choice([0.90, 0.95, 0.99]),
                "quantile_rule": rng.choice(["boundary", "lower"]),
                "max_iterations": 300,
            }
            native = fit(values, weights, tolerance=1e-15, **kwargs)
            reference = reference_fit(values, weights, tolerance=1e-15, **kwargs)
            mismatches = self.compare_result(native, reference)
            self.check(
                f"parity-case-{case_index:03d}",
                not mismatches and native.converged,
                mismatches or f"n={size}, weights={weights is not None}",
            )

    def hard_scenarios(self) -> None:
        symmetric = fit([1, 2, 3, 4, 5], tolerance=1e-15)
        self.check(
            "symmetric-known-center-scale",
            self.close(symmetric.location, 3.0, 1e-12)
            and self.close(symmetric.scale, 1.482602218505602, 1e-12)
            and symmetric.converged,
            {
                "location": symmetric.location,
                "scale": symmetric.scale,
                "objective": symmetric.objective_mean,
                "interval": symmetric.interval,
            },
        )

        outliers = list(range(20)) + [10_000.0]
        robust = fit(outliers, tolerance=1e-15)
        self.check(
            "high-outlier-ratio-center",
            9.0 < robust.location < 11.0 and robust.scale < 10.0,
            {"location": robust.location, "scale": robust.scale},
        )
        self.check(
            "high-outlier-reference-parity",
            not self.compare_result(
                robust, reference_fit(outliers, tolerance=1e-15)
            ),
        )

        rng = random.Random(74074)
        base_values = [rng.gauss(0.0, 1.5) for _ in range(500)]
        base_values += [rng.choice([-80.0, 90.0, 1000.0]) for _ in range(180)]
        base_weights = [rng.choice([0.5, 1.0, 2.0, 7.0]) for _ in base_values]
        base = fit(base_values, base_weights, tolerance=1e-14)
        shifted = fit(
            [value + 12_345.6789 for value in base_values],
            base_weights,
            tolerance=1e-14,
        )
        scaled = fit(
            [-2.5 * value for value in base_values],
            base_weights,
            tolerance=1e-14,
        )
        self.check(
            "translation-only-changes-location",
            self.close(shifted.location, base.location + 12_345.6789, 1e-8)
            and self.close(shifted.scale, base.scale, 1e-10),
            {
                "location-delta": shifted.location - base.location,
                "scale-ratio": shifted.scale / base.scale,
            },
        )
        self.check(
            "scale-transform-changes-location-and-scale",
            self.close(scaled.location, -2.5 * base.location, 1e-7)
            and self.close(scaled.scale, 2.5 * base.scale, 1e-8),
            {"location": scaled.location, "scale": scaled.scale},
        )

        values = []
        weights = []
        for index in range(12_000):
            if index % 13 == 0:
                values.append(float(index % 4))
            elif index % 5 == 0:
                values.append(rng.choice([-100.0, 100.0, 1000.0]))
            else:
                values.append(rng.gauss(0.0, 1.0))
            weights.append(rng.choice([0.25, 0.5, 1.0, 3.0, 10.0]))
        whole = fit(values, weights, tolerance=1e-15)
        cuts = [1, 2, 17, 100, 999, 4096, 11999]
        shards = []
        start = 0
        for cut in cuts:
            shards.append((values[start:cut], weights[start:cut]))
            start = cut
        shards.append((values[start:], weights[start:]))
        split = fit_shards(shards, tolerance=1e-15)
        reversed_split = fit_shards(list(reversed(shards)), tolerance=1e-15)
        self.check(
            "shard-merge-order-independent",
            split.location == whole.location
            and split.scale == whole.scale
            and split.objective_sum == whole.objective_sum
            and reversed_split.location == whole.location,
            {
                "whole": whole.location,
                "split": split.location,
                "reversed": reversed_split.location,
            },
        )
        self.check(
            "shard-merge-reference-parity",
            not self.compare_result(
                whole, reference_fit(values, weights, tolerance=1e-15)
            ),
        )

        separated = fit(
            [0.0, 0.0, 10.0], [0.2, 0.3, 0.5], tolerance=1e-15
        )
        aggregated = fit([0.0, 10.0], [0.5, 0.5], tolerance=1e-15)
        self.check(
            "duplicate-values-aggregate-weights",
            separated.location == aggregated.location
            and separated.scale == aggregated.scale
            and separated.objective_sum == aggregated.objective_sum,
        )

        constant = fit([7.0] * 30)
        self.check(
            "constant-zero-scale",
            constant.location == 7.0
            and constant.scale == 0.0
            and constant.interval == (7.0, 7.0)
            and constant.zero_scale,
        )
        atom = [0.0] * 60 + [1000.0] * 40
        atom_result = fit(atom, tolerance=1e-15, max_iterations=500)
        atom_reference = reference_fit(
            atom, tolerance=1e-15, max_iterations=500
        )
        self.check(
            "zero-mad-duplicate-atom-with-outliers",
            atom_result.converged
            and abs(atom_result.location) < 1e-6
            and atom_result.used_fallback_scale
            and not self.compare_result(atom_result, atom_reference),
            {"location": atom_result.location, "scale": atom_result.scale},
        )

        extreme = fit(
            [1.0, 2.0, 3.0],
            [sys.float_info.max, 1.0, 1.0],
            tolerance=1e-15,
        )
        self.check(
            "extreme-weights-finite",
            all(
                math.isfinite(value)
                for value in (
                    extreme.location,
                    extreme.scale,
                    extreme.objective_sum,
                    extreme.interval_low,
                    extreme.interval_high,
                )
            )
            and extreme.location == 1.0,
        )

        for bad_values, bad_weights in (
            ([], None),
            ([1.0, 2.0], [0.0, 0.0]),
            ([1.0, math.nan], None),
            ([1.0, math.inf], None),
            ([1.0, 2.0], [1.0, -1.0]),
        ):
            try:
                fit(bad_values, bad_weights)
            except Exception:  # noqa: BLE001 - acceptance checks any contract error
                passed = True
            else:
                passed = False
            self.check(f"invalid-input-{len(bad_values)}", passed)

    def abi_and_state(self) -> dict[str, object]:
        options_size = ctypes.sizeof(HuberOptionsStruct)
        result_size = ctypes.sizeof(HuberResultStruct)
        self.check("fixed-options-abi-size", options_size == 48, options_size)
        self.check("fixed-result-abi-size", result_size == 416, result_size)
        return {
            "options_struct_bytes": options_size,
            "result_struct_bytes": result_size,
            "published_state_is_fixed_pod": True,
        }

    def performance_gate(self) -> dict[str, object]:
        report = run_benchmark(
            records=2_000_000, shard_count=8, repeats=5, warmup=1
        )
        median_rate = float(report["median_records_per_second"])
        self.check(
            "throughput-2m-records-per-second-public-api",
            median_rate >= 2_000_000,
            {
                "median_records_per_second": median_rate,
                "rates": report["records_per_second"],
            },
        )
        report["peak_rss_kb_after_benchmark"] = resource.getrusage(
            resource.RUSAGE_SELF
        ).ru_maxrss
        return report

    def run(self) -> int:
        started = time.time()
        ARTIFACTS.mkdir(parents=True, exist_ok=True)
        self.parity_matrix()
        self.hard_scenarios()
        abi = self.abi_and_state()
        performance = self.performance_gate()

        report = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "uid": "5-0074",
            "package": "huber-one",
            "version": native_version(),
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "machine": platform.machine(),
            "cpu_count": os.cpu_count(),
            "checks_total": len(self.checks),
            "checks_passed": sum(1 for check in self.checks if check["passed"]),
            "checks_failed": len(self.failures),
            "overall_pass": not self.failures,
            "abi": abi,
            "performance": performance,
            "checks": self.checks,
            "failures": self.failures,
            "elapsed_seconds": time.time() - started,
        }
        REPORT_PATH.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(
            f"acceptance: {report['checks_passed']}/{report['checks_total']} checks passed; "
            f"median throughput={performance['median_records_per_second']:.0f} records/s; "
            f"report={REPORT_PATH}"
        )
        if self.failures:
            for failure in self.failures:
                print(f"FAIL {failure}", file=sys.stderr)
            return 1
        return 0


if __name__ == "__main__":
    raise SystemExit(Acceptance().run())
