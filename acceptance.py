#!/usr/bin/env python3
"""Deterministic acceptance gate for distributed channel-group normalization.

Run from the repository root with ``python3 acceptance.py``.  The script uses
only the Python standard library plus the project's optional C++ kernel.  It
writes ``artifacts/acceptance-report.json`` and exits non-zero on any failed
contract or performance/memory gate.
"""

from __future__ import annotations

import json
import random
import subprocess
import sys
import tempfile
from array import array
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from dcgn import (  # noqa: E402
    AffineParameters,
    DistributedGroupNorm,
    GroupPlan,
    build_nodes,
    spatial_partition,
    whole_machine_reference,
    compare_batch_result,
)
from dcgn.benchmark import run_benchmark  # noqa: E402

ARTIFACTS = ROOT / "artifacts"
REPORT_PATH = ARTIFACTS / "acceptance-report.json"


class AcceptanceGate:
    def __init__(self) -> None:
        self.checks: list[dict[str, Any]] = []
        self.failures: list[str] = []

    def check(self, name: str, condition: bool, detail: Any = "") -> None:
        record = {"name": name, "passed": bool(condition), "detail": detail}
        self.checks.append(record)
        if not condition:
            self.failures.append(f"{name}: {detail}")

    def arrays_close(self, actual: array[float] | list[float], expected: array[float] | list[float], tolerance: float = 1e-10) -> float:
        worst = 0.0
        for actual_value, expected_value in zip(actual, expected, strict=True):
            scale = max(abs(expected_value), 1e-12)
            worst = max(worst, abs(actual_value - expected_value) / scale)
        return worst

    def random_activation(self, rng: random.Random, n: int, c: int, s: int):
        length = n * c * s
        x = array("d", (rng.gauss(0.0, 1.0) for _ in range(length)))
        dout = array("d", (rng.gauss(0.0, 1.0) for _ in range(length)))
        gamma = array("d", (rng.uniform(0.85, 1.15) for _ in range(c)))
        beta = array("d", (rng.uniform(-0.05, 0.05) for _ in range(c)))
        return x, dout, AffineParameters(gamma, beta)

    def run_case(self, plan: GroupPlan, n: int, s: int, x, dout, affine, shards, kernel: str = "native"):
        nodes = build_nodes(shards, x, plan, s, dout)
        coordinator = DistributedGroupNorm(
            plan, affine, kernel=kernel, parallel=(kernel == "native" and len(shards) > 1)
        )
        result = coordinator.run_batch("acceptance-batch", nodes, n, s)
        reference = whole_machine_reference(x, plan, n, s, affine, dout)
        mismatches = compare_batch_result(result, reference, tolerance=1e-9)
        return result, reference, mismatches

    def hard_contracts(self) -> None:
        rng = random.Random(50070070)
        n, c, s = 4, 7, 40
        x, dout, affine = self.random_activation(rng, n, c, s)
        tail_plan = GroupPlan.from_num_groups(c, 3, eps=1e-5)
        self.check(
            "tail-plan-sizes-are-3-2-2",
            [group.size for group in tail_plan.groups] == [3, 2, 2],
            [group.size for group in tail_plan.groups],
        )
        uneven_shards = spatial_partition(
            ["node-a", "node-b", "node-c", "node-d"], n, s, [12, 10, 9, 9]
        )
        result, reference, mismatches = self.run_case(
            tail_plan, n, s, x, dout, affine, uneven_shards
        )
        self.check("uneven-tail-parity", not mismatches, mismatches[:8])
        tail = tail_plan.groups[-1]
        tail_counts = [result.stats_for(sample, tail.group_id).count for sample in range(n)]
        self.check("short-tail-group-not-omitted", tail_counts == [tail.size * s] * n, tail_counts)
        self.check(
            "cross-node-family-count-is-global",
            all(
                result.stats_for(sample, group.group_id).count == group.size * s
                for sample in range(n)
                for group in tail_plan.groups
            ),
            result.to_summary()["zero_count_families"],
        )

        empty_plan = GroupPlan.from_sizes(
            6, [2, 0, 4], ["active-a", "empty-middle", "active-b"]
        )
        empty_shards = spatial_partition(["empty-node-0", "empty-node-1"], 2, 12, [5, 7])
        ex, edout, eaff = self.random_activation(random.Random(7001), 2, 6, 12)
        empty_result, empty_ref, empty_mismatches = self.run_case(
            empty_plan, 2, 12, ex, edout, eaff, empty_shards
        )
        empty_counts = [
            empty_result.stats_for(sample, "empty-middle").count for sample in range(2)
        ]
        self.check("empty-group-retained-with-zero-count", empty_counts == [0, 0], empty_counts)
        self.check("empty-group-parity", not empty_mismatches, empty_mismatches[:8])
        self.check(
            "empty-group-has-no-channels",
            empty_plan.by_id("empty-middle").size == 0
            and empty_result.empty_group_ids == ("empty-middle",),
            empty_result.empty_group_ids,
        )

        many_empty_plan = GroupPlan.from_num_groups(5, 8)
        many_shards = spatial_partition(["many-0", "many-1"], 2, 16)
        mx, mdout, maff = self.random_activation(random.Random(7002), 2, 5, 16)
        many_result, _, many_mismatches = self.run_case(
            many_empty_plan, 2, 16, mx, mdout, maff, many_shards
        )
        self.check(
            "multiple-trailing-empty-groups",
            len(many_result.empty_group_ids) == 3 and not many_mismatches,
            {"empty": many_result.empty_group_ids, "mismatches": many_mismatches[:5]},
        )

        # Member topology changes over the same immutable logical batch data.
        two_shards = spatial_partition(["member-1", "member-2"], n, s)
        four_shards = spatial_partition(
            ["member-1", "member-2", "member-3", "member-4"], n, s
        )
        two_result, _, two_errors = self.run_case(tail_plan, n, s, x, dout, affine, two_shards)
        four_result, _, four_errors = self.run_case(tail_plan, n, s, x, dout, affine, four_shards)
        output_error = self.arrays_close(two_result.output, four_result.output, 1e-10)
        gamma_error = self.arrays_close(two_result.gamma_grad, four_result.gamma_grad, 1e-10)
        beta_error = self.arrays_close(two_result.beta_grad, four_result.beta_grad, 1e-10)
        self.check("member-change-parity", not two_errors and not four_errors,
                   {"two": two_errors[:4], "four": four_errors[:4]})
        self.check(
            "member-change-numerical-agreement",
            max(output_error, gamma_error, beta_error) < 1e-10,
            {"output": output_error, "gamma": gamma_error, "beta": beta_error},
        )

        # Reversed submission order must produce identical assembled arrays.
        order_nodes_a = build_nodes(uneven_shards, x, tail_plan, s, dout)
        order_nodes_b = list(reversed(build_nodes(uneven_shards, x, tail_plan, s, dout)))
        coordinator_a = DistributedGroupNorm(tail_plan, affine, kernel="native", parallel=False)
        coordinator_b = DistributedGroupNorm(tail_plan, affine, kernel="native", parallel=False)
        order_a = coordinator_a.run_batch("order-a", order_nodes_a, n, s)
        order_b = coordinator_b.run_batch("order-b", order_nodes_b, n, s)
        self.check(
            "submission-order-byte-stable",
            list(order_a.output) == list(order_b.output)
            and list(order_a.gamma_grad) == list(order_b.gamma_grad)
            and list(order_a.beta_grad) == list(order_b.beta_grad),
        )

    def randomized_parity(self) -> None:
        rng = random.Random(50070070)
        for case_index in range(48):
            n = rng.randint(1, 5)
            c = rng.randint(1, 20)
            s = rng.randint(1, 32)
            group_count = rng.randint(1, min(c + 2, 8))
            plan = GroupPlan.from_num_groups(c, group_count)
            node_count = rng.randint(1, min(4, max(1, s)))
            shards = spatial_partition(
                [f"random-node-{index}" for index in range(node_count)], n, s
            )
            x, dout, affine = self.random_activation(rng, n, c, s)
            kernel = "pure" if case_index % 9 == 0 else "native"
            try:
                result, reference, mismatches = self.run_case(
                    plan, n, s, x, dout, affine, shards, kernel=kernel
                )
                detail = {
                    "shape": [n, c, s],
                    "groups": group_count,
                    "nodes": node_count,
                    "kernel": kernel,
                    "mismatches": mismatches[:4],
                }
                self.check(f"random-parity-{case_index:03d}", not mismatches, detail)
                identity_ok = set(result.family_stats) == set(reference.family_stats)
                self.check(f"random-identity-{case_index:03d}", identity_ok, list(result.group_identity_order))
            except Exception as exc:  # noqa: BLE001 - gate records all failures
                self.check(
                    f"random-parity-{case_index:03d}",
                    False,
                    f"{type(exc).__name__}: {exc}",
                )

    def recovery_subprocess(self) -> dict[str, Any]:
        root = ROOT
        with tempfile.TemporaryDirectory(prefix="dcgn-acceptance-recovery-") as temporary:
            workdir = Path(temporary) / "recovery"
            first = subprocess.run(
                [sys.executable, "-m", "dcgn.recovery_demo", "--workdir", str(workdir), "--stage", "first"],
                cwd=root,
                text=True,
                capture_output=True,
                check=False,
            )
            self.check(
                "recovery-first-stage-simulated-crash",
                first.returncode == 42,
                {"returncode": first.returncode, "stderr": first.stderr[-1000:]},
            )
            resume = subprocess.run(
                [sys.executable, "-m", "dcgn.recovery_demo", "--workdir", str(workdir), "--stage", "resume"],
                cwd=root,
                text=True,
                capture_output=True,
                check=False,
            )
            self.check(
                "recovery-resume-process-exit-zero",
                resume.returncode == 0,
                {"returncode": resume.returncode, "stderr": resume.stderr[-2000:], "stdout": resume.stdout[-2000:]},
            )
            report_path = workdir / "recovery-result.json"
            if report_path.is_file():
                report = json.loads(report_path.read_text(encoding="utf-8"))
                self.check("recovery-numerical-contract", report.get("passed") is True, report)
                self.check(
                    "recovery-tolerance-1e-7",
                    max(
                        report.get("max_output_relative_error", 1.0),
                        report.get("max_gamma_grad_relative_error", 1.0),
                        report.get("max_beta_grad_relative_error", 1.0),
                    )
                    < 1e-7,
                    {
                        key: report.get(key)
                        for key in (
                            "max_output_relative_error",
                            "max_gamma_grad_relative_error",
                            "max_beta_grad_relative_error",
                            "reused_journal_nodes",
                        )
                    },
                )
                return report
        return {}

    def performance_gate(self) -> dict[str, Any]:
        benchmark = run_benchmark(repeats=5)
        self.check("speedup-at-least-1.20x-over-per-group-baseline", benchmark["passed_speedup"], {
            "speedup_median": benchmark["speedup_median"],
            "baseline_median_seconds": benchmark["baseline"]["median_seconds"],
            "optimized_median_seconds": benchmark["optimized"]["median_seconds"],
        })
        self.check("extra-memory-below-35-percent-activation", benchmark["memory"]["passed_memory"], {
            "accounted_extra_ratio": benchmark["memory"]["accounted_extra_ratio"],
            "activation_bytes_per_node": benchmark["memory"]["activation_bytes_per_node"],
            "extra_workspace_bytes_per_node": benchmark["memory"]["extra_workspace_bytes_per_node"],
        })
        return benchmark

    def run(self) -> int:
        ARTIFACTS.mkdir(parents=True, exist_ok=True)
        self.hard_contracts()
        self.randomized_parity()
        recovery = self.recovery_subprocess()
        benchmark = self.performance_gate()
        report = {
            "uid": "5-0070",
            "component": "dcgn-distributed-channel-group-normalization",
            "check_count": len(self.checks),
            "passed_count": sum(1 for check in self.checks if check["passed"]),
            "failed_count": len(self.failures),
            "passed": not self.failures,
            "failures": self.failures,
            "checks": self.checks,
            "recovery": recovery,
            "benchmark": benchmark,
        }
        REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"Acceptance checks: {report['passed_count']}/{report['check_count']} passed")
        print(
            "Benchmark speedup median "
            f"{benchmark['speedup_median']:.3f}x (gate >= 1.20x), "
            f"memory ratio {benchmark['memory']['accounted_extra_ratio']:.6f} "
            "(gate < 0.35)"
        )
        if self.failures:
            print("Failures:")
            for failure in self.failures:
                print(f"- {failure}")
            print(f"Report written to {REPORT_PATH}")
            return 1
        print(f"Recovery report: {recovery.get('passed', False)}")
        print(f"Report written to {REPORT_PATH}")
        return 0


if __name__ == "__main__":
    raise SystemExit(AcceptanceGate().run())
