#!/usr/bin/env python3
"""Independent acceptance gates for batch-ot-allocator.

Runs unit tests, randomized differential checks against the full-batch
float64 reference, permutation/tie checks, the 1.6x throughput gate, and the
40% blocked-cost memory gate.  Writes machine-readable reports under
``artifacts/``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
ARTIFACTS.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT))

from batch_ot import allocate  # noqa: E402
from batch_ot.costs import MaskedFeatureCost  # noqa: E402
from batch_ot.gradients import masked_feature_gradients  # noqa: E402
from batch_ot.reference import full_batch_transport, reference_assignment  # noqa: E402


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def run_unit_tests() -> dict:
    log_path = ARTIFACTS / "unit-test.log"
    loader = unittest.TestLoader()
    suite = loader.discover(str(ROOT / "tests"), pattern="test_*.py")
    with log_path.open("w", encoding="utf-8") as log:
        runner = unittest.TextTestRunner(stream=log, verbosity=2)
        result = runner.run(suite)
    report = {
        "passed": result.wasSuccessful(),
        "tests_run": result.testsRun,
        "failures": len(result.failures),
        "errors": len(result.errors),
        "log": str(log_path.relative_to(ROOT)),
    }
    print(f"[unit] {report['tests_run']} tests, passed={report['passed']}")
    return report


def random_case(seed: int, n: int, m: int, d: int):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, d))
    y = rng.normal(size=(m, d))
    mask_x = rng.random((n, d)) >= 0.18
    mask_y = rng.random((m, d)) >= 0.18
    x[0, 0] = np.nan
    mask_x[0, 0] = False
    y[-1, -1] = np.nan
    mask_y[-1, -1] = False
    wa = rng.random(n) + 0.25
    wb = rng.random(m) + 0.25
    return x, y, mask_x, mask_y, wa / wa.sum(), wb / wb.sum()


def run_correctness_gate() -> dict:
    max_cost_rel = 0.0
    max_plan_rel = 0.0
    max_grad_rel = 0.0
    max_perm_plan_diff = 0.0
    cases = [
        (101, 24, 19, 5),
        (102, 48, 37, 8),
        (103, 73, 51, 12),
    ]

    for seed, n, m, d in cases:
        x, y, mx, my, wa, wb = random_case(seed, n, m, d)
        result = allocate(
            x,
            y,
            mask_x=mx,
            mask_y=my,
            weights_a=wa,
            weights_b=wb,
            block_rows=7,
            k_neighbors=12,
            max_rounds=30,
        )
        provider = MaskedFeatureCost(x, y, mx, my)
        full_cost = provider.block_cost(0, n)
        reference = full_batch_transport(full_cost, wa, wb)

        cost_rel = abs(result.cost - reference.cost) / max(1.0, abs(reference.cost))
        ref_dense = reference.plan.toarray()
        plan_rel = np.max(np.abs(result.plan.toarray() - ref_dense)) / max(
            1.0, float(np.max(np.abs(ref_dense)))
        )
        gx_ref, gy_ref = masked_feature_gradients(
            reference.plan,
            provider.x_observed,
            provider.y_observed,
            mx,
            my,
        )
        grad_rel = max(
            np.max(np.abs(result.grad_x - gx_ref)) / max(1.0, np.max(np.abs(gx_ref))),
            np.max(np.abs(result.grad_y - gy_ref)) / max(1.0, np.max(np.abs(gy_ref))),
        )
        np.testing.assert_allclose(result.row_totals, wa, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(result.col_totals, wb, rtol=1e-10, atol=1e-12)

        rng = np.random.default_rng(seed + 900)
        pa = rng.permutation(n)
        pb = rng.permutation(m)
        shuffled = allocate(
            x[pa],
            y[pb],
            mask_x=mx[pa],
            mask_y=my[pb],
            weights_a=wa[pa],
            weights_b=wb[pb],
            block_rows=7,
            k_neighbors=12,
        )
        inv_a = np.argsort(pa)
        inv_b = np.argsort(pb)
        mapped = shuffled.plan.toarray()[inv_a, :][:, inv_b]
        perm_diff = float(np.max(np.abs(mapped - result.plan.toarray())))

        max_cost_rel = max(max_cost_rel, cost_rel)
        max_plan_rel = max(max_plan_rel, plan_rel)
        max_grad_rel = max(max_grad_rel, grad_rel)
        max_perm_plan_diff = max(max_perm_plan_diff, perm_diff)

    # Explicit duplicate-cost tie with stable IDs and shuffled coordinates.
    tie_cost = np.array(
        [
            [1.0, 1.0, 4.0, 9.0],
            [1.0, 1.0, 3.0, 8.0],
            [5.0, 2.0, 2.0, 7.0],
            [6.0, 3.0, 2.0, 6.0],
        ]
    )
    unit = np.full(4, 0.25)
    ids_a = [f"source-{i}" for i in range(4)]
    ids_b = [f"target-{j}" for j in range(4)]
    tie_original = allocate(
        cost=tie_cost,
        weights_a=unit,
        weights_b=unit,
        ids_a=ids_a,
        ids_b=ids_b,
        k_neighbors=4,
    )
    rng = np.random.default_rng(202)
    pa = rng.permutation(4)
    pb = rng.permutation(4)
    tie_shuffled = allocate(
        cost=tie_cost[np.ix_(pa, pb)],
        weights_a=unit[pa],
        weights_b=unit[pb],
        ids_a=[ids_a[i] for i in pa],
        ids_b=[ids_b[j] for j in pb],
        k_neighbors=4,
    )

    def identity_edges(result, row_ids, col_ids):
        return sorted(
            (row_ids[int(i)], col_ids[int(j)], round(float(w), 12))
            for i, j, w in result.edge_table()
            if w > 1e-10
        )

    tie_edges_equal = identity_edges(tie_original, ids_a, ids_b) == identity_edges(
        tie_shuffled, [ids_a[i] for i in pa], [ids_b[j] for j in pb]
    )
    assignment = reference_assignment(tie_cost)
    tie_scale_error = abs(tie_original.cost * 4.0 - assignment.cost) / assignment.cost

    checks = {
        "cases": len(cases),
        "max_cost_relative_error": max_cost_rel,
        "max_plan_relative_error": max_plan_rel,
        "max_gradient_relative_error": max_grad_rel,
        "max_permutation_plan_absolute_difference": max_perm_plan_diff,
        "duplicate_tie_identity_edges_stable": bool(tie_edges_equal),
        "duplicate_tie_unit_scale_relative_error": tie_scale_error,
    }
    passed = (
        max_cost_rel < 1e-6
        and max_plan_rel < 1e-6
        and max_grad_rel < 1e-6
        and max_perm_plan_diff < 1e-10
        and tie_edges_equal
        and tie_scale_error < 1e-10
    )
    checks["passed"] = passed
    print(f"[correctness] passed={passed} max_cost_rel={max_cost_rel:.3e}")
    return checks


def run_benchmark_child(mode: str, output: Path, iters: int = 3, warmup: int = 1) -> dict:
    command = [
        sys.executable,
        "-m",
        "batch_ot.benchmark",
        "--mode",
        mode,
        "--iters",
        str(iters),
        "--warmup",
        str(warmup),
        "--output",
        str(output),
    ]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    log_path = ARTIFACTS / f"benchmark-{mode}.log"
    with log_path.open("w", encoding="utf-8") as log:
        subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    return json.loads(output.read_text(encoding="utf-8"))


def run_performance_gate() -> dict:
    sharded_path = ARTIFACTS / "benchmark-sharded.json"
    baseline_path = ARTIFACTS / "benchmark-baseline.json"
    sharded = run_benchmark_child("sharded", sharded_path)
    baseline = run_benchmark_child("baseline", baseline_path)
    speedup = baseline["median_ms"] / sharded["median_ms"]
    cost_rel = abs(sharded["cost"] - baseline["cost"]) / max(1.0, abs(baseline["cost"]))
    report = {
        "workload": {
            "n_a": sharded["n_a"],
            "n_b": sharded["n_b"],
            "d": sharded["d"],
            "iters": sharded["iters"],
            "warmup": sharded["warmup"],
        },
        "baseline_median_ms": baseline["median_ms"],
        "sharded_median_ms": sharded["median_ms"],
        "baseline_samples_ms": baseline["samples_ms"],
        "sharded_samples_ms": sharded["samples_ms"],
        "speedup_median": speedup,
        "throughput_ratio_pairs_per_second": sharded["pairs_per_second_median"]
        / baseline["pairs_per_second_median"],
        "sharded_pairs_per_second_median": sharded["pairs_per_second_median"],
        "baseline_pairs_per_second_median": baseline["pairs_per_second_median"],
        "cost_relative_difference": cost_rel,
        "gate_speedup_min": 1.6,
        "gate_cost_relative_max": 1e-6,
        "passed": speedup >= 1.6 and cost_rel < 1e-6,
    }
    write_json(ARTIFACTS / "benchmark-report.json", report)
    print(f"[performance] speedup={speedup:.3f}x cost_rel={cost_rel:.3e} passed={report['passed']}")
    return report


def run_memory_gate() -> dict:
    memory_path = ARTIFACTS / "memory-report.json"
    command = [
        sys.executable,
        "-m",
        "batch_ot.benchmark",
        "--mode",
        "sharded",
        "--memory",
        "--output",
        str(memory_path),
    ]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    log_path = ARTIFACTS / "memory-run.log"
    with log_path.open("w", encoding="utf-8") as log:
        subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    measured = json.loads(memory_path.read_text(encoding="utf-8"))
    report = {
        "measurement": "maximum simultaneous blocked pairwise-cost working buffers",
        "dense_cost_bytes": measured["dense_cost_bytes"],
        "streaming_block_bytes": measured["streaming_block_bytes"],
        "streaming_block_ratio_to_dense_cost": measured[
            "streaming_block_ratio_to_dense_cost"
        ],
        "tracemalloc_peak_bytes_including_candidate_graph_and_runtime": measured[
            "tracemalloc_peak_bytes"
        ],
        "max_rss_kb": measured["max_rss_kb"],
        "candidate_edges": measured["candidate_edges"],
        "gate_ratio_max": 0.40,
        "passed": measured["streaming_block_ratio_to_dense_cost"] < 0.40,
    }
    write_json(ARTIFACTS / "memory-gate.json", report)
    print(
        f"[memory] block_ratio={report['streaming_block_ratio_to_dense_cost']:.3f} "
        f"passed={report['passed']}"
    )
    return report


def main() -> int:
    report: dict[str, Any] = {
        "uid": "5-0003",
        "component": "batch-ot-allocator",
        "generated_at_utc": utc_now(),
        "python": sys.version.split()[0],
        "checks": {},
        "gates": {},
    }

    unit = run_unit_tests()
    correctness = run_correctness_gate()
    performance = run_performance_gate()
    memory = run_memory_gate()

    report["checks"]["unit_tests"] = unit
    report["checks"]["correctness"] = correctness
    report["gates"]["performance"] = performance
    report["gates"]["memory"] = memory
    report["overall_passed"] = bool(
        unit["passed"] and correctness["passed"] and performance["passed"] and memory["passed"]
    )
    report["requirements"] = {
        "relative_error_max": 1e-6,
        "throughput_speedup_min": 1.6,
        "memory_ratio_max": 0.40,
        "permutation_semantics": "canonical stable IDs/content order and mapped sparse plan",
        "tail_samples": "all positive marginals retained; sparse basic support has N+M-1 edges",
        "duplicate_weights": "marginals summed once and balanced LP constraints preserve totals",
        "collision_handling": "exact sparse transportation LP plus reduced-cost certification",
    }
    write_json(ARTIFACTS / "acceptance-report.json", report)
    print(f"[acceptance] overall_passed={report['overall_passed']}")
    return 0 if report["overall_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
