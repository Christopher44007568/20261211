#!/usr/bin/env python3
"""End-to-end acceptance gate for the gradient-penalty training term."""

from __future__ import annotations

import json
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from gradient_penalty import (  # noqa: E402
    MLPCritic,
    gradient_penalty,
    make_shards,
    run_worker_gradient_penalty,
    stepwise_gradient_penalty,
)
from gradient_penalty.benchmark import (  # noqa: E402
    benchmark_report,
    max_relative_error,
)

TOLERANCE = 1e-6


class AcceptanceReport:
    def __init__(self) -> None:
        self.checks: list[dict[str, Any]] = []

    def check(
        self,
        name: str,
        passed: bool,
        detail: str = "",
        **metrics: float | int | str | bool,
    ) -> bool:
        item: dict[str, Any] = {
            "name": name,
            "passed": bool(passed),
            "detail": detail,
            "metrics": metrics,
        }
        self.checks.append(item)
        status = "PASS" if passed else "FAIL"
        print(f"[{status}] {name} {detail}")
        return bool(passed)

    @property
    def passed(self) -> bool:
        return all(item["passed"] for item in self.checks)


def compare_results(
    report: AcceptanceReport,
    name: str,
    actual: Any,
    expected: Any,
    tolerance: float = TOLERANCE,
) -> float:
    penalty_error = max_relative_error(actual.penalty, expected.penalty)
    input_error = max_relative_error(actual.input_gradients, expected.input_gradients)
    parameter_errors = [
        max_relative_error(got, want)
        for got, want in zip(actual.parameter_gradients, expected.parameter_gradients)
    ]
    parameter_error = max(parameter_errors or [0.0])
    worst = max(penalty_error, input_error, parameter_error)
    report.check(
        name,
        worst < tolerance,
        f"worst_relative_error={worst:.3e}",
        penalty_relative_error=penalty_error,
        input_gradient_relative_error=input_error,
        parameter_gradient_relative_error=parameter_error,
        tolerance=tolerance,
    )
    return worst


def run_correctness_checks(report: AcceptanceReport) -> None:
    torch.manual_seed(20261211)
    torch.set_num_threads(1)

    batch_size = 24
    input_dim = 12
    model = MLPCritic(input_dim, (24, 24)).double()
    real = torch.randn(batch_size * 2, input_dim, dtype=torch.float64).view(
        batch_size,
        2,
        input_dim,
    )[:, 0, :]
    fake = torch.randn(batch_size, input_dim, dtype=torch.float64)
    alpha = torch.rand(batch_size, dtype=torch.float64)

    report.check(
        "non_contiguous_input_fixture",
        not real.is_contiguous(),
        f"strides={real.stride()}",
    )
    fast = gradient_penalty(
        model,
        real,
        fake,
        alpha=alpha,
        chunk_size=5,
        precision=torch.float64,
    )
    reference = stepwise_gradient_penalty(
        model,
        real,
        fake,
        alpha=alpha,
        precision=torch.float64,
    )
    compare_results(report, "float64_penalty_two_reverse_outputs", fast, reference)
    report.check(
        "all_correctness_outputs_finite",
        bool(
            torch.isfinite(fast.penalty).all()
            and torch.isfinite(fast.input_gradients).all()
            and all(torch.isfinite(gradient).all() for gradient in fast.parameter_gradients)
        ),
    )

    contiguous_real = real.contiguous()
    contiguous_fast = gradient_penalty(
        model,
        contiguous_real,
        fake,
        alpha=alpha,
        chunk_size=5,
        precision=torch.float64,
    )
    stride_error = max_relative_error(
        contiguous_fast.input_gradients,
        fast.input_gradients,
    )
    report.check(
        "strided_view_matches_contiguous_view",
        stride_error < TOLERANCE,
        f"input_gradient_relative_error={stride_error:.3e}",
        relative_error=stride_error,
    )


def run_empty_batch_checks(report: AcceptanceReport) -> None:
    for shape, input_dim in [((0, 8), 8), ((0, 3, 4, 4), 48)]:
        model = MLPCritic(input_dim, (16,)).double()
        real = torch.empty(*shape, dtype=torch.float64)
        fake = torch.empty(*shape, dtype=torch.float64)
        result = gradient_penalty(model, real, fake, seed=7, chunk_size=4)
        passed = (
            float(result.penalty) == 0.0
            and tuple(result.input_gradients.shape) == shape
            and torch.count_nonzero(result.input_gradients).item() == 0
            and all(torch.count_nonzero(g).item() == 0 for g in result.parameter_gradients)
            and all(torch.isfinite(g).all() for g in result.parameter_gradients)
        )
        report.check(f"empty_batch_{len(shape)}d_shape", passed, f"shape={shape}")

    worker_result = run_worker_gradient_penalty(
        MLPCritic(4, (8,)).double(),
        torch.empty(0, 4, dtype=torch.float64),
        torch.empty(0, 4, dtype=torch.float64),
        workers=2,
        seed=3,
    )
    report.check(
        "empty_batch_worker_partition",
        float(worker_result.penalty) == 0.0
        and worker_result.input_gradients.shape == (0, 4)
        and worker_result.worker_reports == [],
    )


def run_half_precision_check(report: AcceptanceReport) -> None:
    torch.manual_seed(88004)
    batch_size = 16
    input_dim = 10
    half_model = MLPCritic(input_dim, (16, 16)).half()
    real_half = torch.randn(batch_size, input_dim, dtype=torch.float16)
    fake_half = torch.randn(batch_size, input_dim, dtype=torch.float16)
    alpha = torch.rand(batch_size, dtype=torch.float64)

    result = gradient_penalty(
        half_model,
        real_half,
        fake_half,
        alpha=alpha,
        precision="auto",
        chunk_size=4,
    )
    oracle = MLPCritic(input_dim, (16, 16)).double()
    oracle.load_state_dict(
        {name: value.double() for name, value in half_model.state_dict().items()}
    )
    reference = stepwise_gradient_penalty(
        oracle,
        real_half.double(),
        fake_half.double(),
        alpha=alpha,
        precision=torch.float64,
    )
    compare_results(report, "half_precision_promoted_to_high_precision", result, reference)
    storage_restored = all(
        parameter.dtype == torch.float16 for parameter in half_model.parameters()
    )
    report.check(
        "half_parameter_storage_restored",
        storage_restored and result.compute_dtype == torch.float64,
        f"compute_dtype={result.compute_dtype}",
    )


def run_tail_and_small_gradient_checks(report: AcceptanceReport) -> None:
    for batch_size in [1, 2, 3, 5, 7, 13, 31, 33]:
        model = MLPCritic(4, (8,)).double()
        real = torch.randn(batch_size, 4, dtype=torch.float64)
        fake = torch.randn(batch_size, 4, dtype=torch.float64)
        alpha = torch.rand(batch_size, dtype=torch.float64)
        reference = stepwise_gradient_penalty(
            model,
            real,
            fake,
            alpha=alpha,
            precision=torch.float64,
        )
        for chunk_size in [1, 2, 3, 5, 16]:
            result = gradient_penalty(
                model,
                real,
                fake,
                alpha=alpha,
                chunk_size=chunk_size,
                precision=torch.float64,
            )
            worst = max(
                max_relative_error(result.penalty, reference.penalty),
                max_relative_error(result.input_gradients, reference.input_gradients),
                max(
                    [
                        max_relative_error(got, want)
                        for got, want in zip(
                            result.parameter_gradients,
                            reference.parameter_gradients,
                        )
                    ]
                    or [0.0]
                ),
            )
            report.check(
                f"tail_coverage_B{batch_size}_chunk{chunk_size}",
                worst < TOLERANCE,
                f"worst_relative_error={worst:.3e}",
            )

    model = MLPCritic(6, (8,)).double()
    with torch.no_grad():
        model.network[-1].weight.mul_(1e-8)
        model.network[-1].bias.mul_(1e-8)
    real = torch.randn(4, 6, dtype=torch.float64)
    fake = torch.randn(4, 6, dtype=torch.float64)
    alpha = torch.rand(4, dtype=torch.float64)
    result = gradient_penalty(
        model,
        real,
        fake,
        alpha=alpha,
        chunk_size=2,
        precision=torch.float64,
    )
    reference = stepwise_gradient_penalty(
        model,
        real,
        fake,
        alpha=alpha,
        precision=torch.float64,
    )
    small_error = max_relative_error(
        result.input_gradients,
        reference.input_gradients,
        epsilon=1e-30,
    )
    report.check(
        "tiny_gradients_remain_nonzero_and_accurate",
        float(result.input_gradients.abs().max()) > 0.0 and small_error < TOLERANCE,
        f"max_input_gradient={float(result.input_gradients.abs().max()):.3e}, "
        f"relative_error={small_error:.3e}",
    )


def run_worker_identity_checks(report: AcceptanceReport) -> None:
    torch.manual_seed(50004)
    batch_size = 37
    input_dim = 8
    model = MLPCritic(input_dim, (16, 16)).double()
    real = torch.randn(batch_size * 2, input_dim, dtype=torch.float64).view(
        batch_size,
        2,
        input_dim,
    )[:, 0, :]
    fake = torch.randn(batch_size, input_dim, dtype=torch.float64)
    seed = 20261211
    single = gradient_penalty(
        model,
        real,
        fake,
        seed=seed,
        chunk_size=7,
        precision=torch.float64,
    )

    for workers, mode in [
        (1, "contiguous"),
        (2, "contiguous"),
        (3, "contiguous"),
        (4, "strided"),
        (8, "strided"),
    ]:
        result = run_worker_gradient_penalty(
            model,
            real,
            fake,
            workers=workers,
            mode=mode,
            backend="sequential",
            seed=seed,
            chunk_size=7,
            precision=torch.float64,
        )
        expected_shards = make_shards(batch_size, workers, mode)
        identity_ok = len(result.worker_reports) == len(expected_shards)
        for worker_report, shard in zip(result.worker_reports, expected_shards):
            identity_ok = identity_ok and torch.equal(
                worker_report.sample_ids,
                shard.indices,
            )
            identity_ok = identity_ok and torch.allclose(
                result.interpolation[worker_report.sample_ids],
                worker_report.interpolation,
                atol=1e-12,
                rtol=1e-12,
            )
        worst = compare_results(
            report,
            f"worker_identity_{workers}x_{mode}",
            result,
            single,
        )
        report.check(
            f"worker_sample_identity_{workers}x_{mode}",
            identity_ok and worst < TOLERANCE,
            "canonical ids and interpolation rows bound by global index",
        )

    process_result = run_worker_gradient_penalty(
        model,
        real,
        fake,
        workers=2,
        mode="contiguous",
        backend="process",
        seed=seed,
        chunk_size=4,
        precision=torch.float64,
    )
    compare_results(report, "real_process_workers_2_match", process_result, single)
    report.check(
        "process_worker_identity_partition",
        process_result.sample_ids.tolist() == list(range(batch_size)),
    )


def run_performance_gates(report: AcceptanceReport) -> dict[str, Any]:
    benchmark = benchmark_report(
        ROOT / "artifacts" / "benchmark-report.json",
        check=False,
        include_memory=True,
        performance_kwargs={
            "batch_size": 128,
            "input_dim": 64,
            "hidden_sizes": (128, 128),
            "dtype": torch.float64,
            "rounds": 5,
            "warmup": 1,
            "chunk_size": 32,
            "threads": 8,
            "seed": 20261211,
        },
    )
    performance = benchmark["performance"]
    memory = benchmark["memory"]
    report.check(
        "throughput_speedup_at_least_1_6x",
        performance["speed_gate_passed"],
        f"speedup={performance['speedup']:.3f}x",
        speedup=performance["speedup"],
        required_speedup=performance["required_speedup"],
    )
    report.check(
        "benchmark_relative_error_below_1e_6",
        performance["accuracy_gate_passed"],
        f"worst_relative_error={performance['worst_relative_error']:.3e}",
        worst_relative_error=performance["worst_relative_error"],
    )
    report.check(
        "peak_resource_below_2x_full_graph",
        memory["memory_gate_passed"],
        f"rss_ratio={memory['memory_ratio']:.3f}",
        memory_ratio=memory["memory_ratio"],
        fast_peak_rss_kib=memory["fast_peak_rss_kib"],
        full_graph_peak_rss_kib=memory["full_graph_peak_rss_kib"],
    )
    return benchmark


def main() -> int:
    report = AcceptanceReport()
    benchmark: dict[str, Any] | None = None
    unexpected_error = ""
    try:
        run_correctness_checks(report)
        run_empty_batch_checks(report)
        run_half_precision_check(report)
        run_tail_and_small_gradient_checks(report)
        run_worker_identity_checks(report)
        benchmark = run_performance_gates(report)
    except Exception:
        unexpected_error = traceback.format_exc()
        print(unexpected_error, file=sys.stderr)
        report.check("acceptance_runner_no_unexpected_error", False, unexpected_error[-500:])

    artifacts_dir = ROOT / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "uid": "5-0004",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "torch_version": torch.__version__,
        "tolerance": TOLERANCE,
        "ok": report.passed and not unexpected_error,
        "checks": report.checks,
        "benchmark": benchmark,
    }
    output_path = artifacts_dir / "acceptance-report.json"
    output_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"\nAcceptance report: {output_path}")
    print(f"Checks passed: {sum(item['passed'] for item in report.checks)}/{len(report.checks)}")
    print("ACCEPTANCE", "PASS" if payload["ok"] else "FAIL")
    return 0 if payload["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
