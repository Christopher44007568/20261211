#!/usr/bin/env python3
"""End-to-end acceptance for the multi-worker low-precision linear layer."""

from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

for candidate in glob.glob("/home/hj/.local/lib/python*/site-packages") + [
    str(Path.home() / ".local" / "lib" / "python3.12" / "site-packages"),
]:
    if Path(candidate).is_dir() and candidate not in sys.path:
        sys.path.insert(0, candidate)

import torch

from mw_lp_matmul import LowPrecisionConfig, compare_linear_case, run_benchmark
from tests.test_correctness import CORRECTNESS_CASES

ARTIFACTS = ROOT / "artifacts"
CORRECTNESS_PATH = ARTIFACTS / "acceptance-correctness.json"
BENCHMARK_PATH = ARTIFACTS / "acceptance-benchmark.json"
TOLERANCE = 5.0e-3


def _worst_metric(results: list[dict], key: str) -> float:
    values = []
    for result in results:
        section = result.get(key)
        if section:
            values.append(float(section["normalized_max_error"]))
    return max(values, default=0.0)


def run_correctness_artifact() -> dict:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    results = [compare_linear_case(**case).to_dict() for case in CORRECTNESS_CASES]

    worker_results = []
    for workers in (1, 2, 3, 4, 8):
        result = compare_linear_case(
            name=f"acceptance-worker-count-{workers}",
            in_features=48,
            out_features=32,
            row_count=64,
            num_workers=workers,
            seed=500 + workers,
            input_scale=0.6,
            upstream_scale=0.25,
        )
        worker_results.append(result.to_dict())

    strict_small = compare_linear_case(
        name="acceptance-strict-absolute-small",
        in_features=48,
        out_features=32,
        row_count=64,
        num_workers=4,
        seed=314159,
        input_scale=0.2,
        upstream_scale=0.1,
        config=LowPrecisionConfig(
            dtype=torch.float16,
            accumulation_dtype=torch.float32,
            output_dtype=torch.float16,
            torch_threads=1,
        ),
        tolerance=TOLERANCE,
    ).to_dict()

    all_results = results + worker_results + [strict_small]
    worst = {
        "forward_normalized_max_error": _worst_metric(all_results, "forward"),
        "input_gradient_normalized_max_error": _worst_metric(all_results, "input_gradient"),
        "weight_gradient_normalized_max_error": _worst_metric(all_results, "weight_gradient"),
        "bias_gradient_normalized_max_error": _worst_metric(all_results, "bias_gradient"),
    }
    all_passed = all(bool(result["passed"]) for result in all_results)
    strict_absolute_passed = (
        strict_small["forward"]["max_absolute_error"] < TOLERANCE
        and strict_small["input_gradient"]["max_absolute_error"] < TOLERANCE
        and strict_small["weight_gradient"]["max_absolute_error"] < TOLERANCE
        and strict_small["bias_gradient"]["max_absolute_error"] < TOLERANCE
    )
    payload = {
        "uid": "5-0005",
        "tolerance": TOLERANCE,
        "metric": (
            "normalized_max_abs_error = max|actual-reference| / "
            "max(max|actual|, max|reference|); relative Frobenius is also reported"
        ),
        "precision_profile": "FP16 operands, FP32 shard accumulation, FP16 output",
        "all_passed": all_passed and strict_absolute_passed,
        "strict_absolute_small_passed": strict_absolute_passed,
        "worst": worst,
        "cases": results,
        "worker_count_cases": worker_results,
        "strict_absolute_small": strict_small,
    }
    CORRECTNESS_PATH.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return payload


def run_benchmark_artifact() -> dict:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    report = run_benchmark(
        warmup_iterations=10,
        measured_iterations=30,
        workers=8,
        torch_threads=1,
        control_threads=8,
        memory_samples=3,
    )
    payload = report.to_dict()
    BENCHMARK_PATH.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return payload


def run_acceptance() -> tuple[dict, dict]:
    print("\n=== Correctness and determinism acceptance ===")
    correctness = run_correctness_artifact()
    print(
        f"correctness all_passed={correctness['all_passed']} "
        f"worst={json.dumps(correctness['worst'], ensure_ascii=False)}"
    )
    print(f"wrote {CORRECTNESS_PATH.relative_to(ROOT)}")

    print("\n=== Throughput and memory acceptance ===")
    benchmark = run_benchmark_artifact()
    from mw_lp_matmul.benchmark import BenchmarkReport

    # Reconstruct a renderable report from the persisted dictionary for console.
    render_report = BenchmarkReport(**benchmark)
    print(render_report.render())
    print(f"wrote {BENCHMARK_PATH.relative_to(ROOT)}")
    return correctness, benchmark


def main() -> int:
    correctness, benchmark = run_acceptance()
    if not correctness["all_passed"]:
        print("CORRECTNESS ACCEPTANCE FAILED", file=sys.stderr)
        return 1
    if not benchmark["passed"]:
        print("PERFORMANCE/MEMORY ACCEPTANCE FAILED", file=sys.stderr)
        return 1
    print("\nALL ACCEPTANCE GATES PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
