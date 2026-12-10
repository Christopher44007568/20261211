"""End-to-end acceptance checks for the 5-0018 distillation delivery."""

from __future__ import annotations

import json
import os
import platform
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any, Callable

import numpy as np

from . import benchmark as benchmark_module
from .errors import UnconfirmedTeacherError
from .model import TwoLayerStudent
from .numeric import assert_close_float64
from .scenarios import (
    build_adversarial_scenario,
    centralized_numpy_reference,
    centralized_torch_reference,
    make_student_from_state,
)
from .shards import TeacherRegistry
from .trainer import DistillationTrainer


REPO_ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = REPO_ROOT / "artifacts"
TOLERANCE = 1e-6


def _environment_report() -> dict[str, Any]:
    report: dict[str, Any] = {
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
    }
    try:
        import numpy as np
        report["numpy"] = np.__version__
    except Exception as exc:  # pragma: no cover - environment guard
        report["numpy_error"] = repr(exc)
    try:
        import torch
        report["torch"] = torch.__version__
    except Exception:
        report["torch"] = None
    native_path = REPO_ROOT / "distill_shard" / "native" / "kd_kernel.so"
    report["native_library_exists"] = native_path.exists()
    return report


def _compare_step_result(
    result: Any,
    reference: dict[str, Any],
    *,
    tolerance: float = TOLERANCE,
) -> dict[str, Any]:
    metrics: dict[str, Any] = {
        "loss": assert_close_float64(
            np.asarray([result.loss], dtype=np.float64),
            np.asarray([reference["loss"]], dtype=np.float64),
            absolute_tolerance=tolerance,
            relative_l2_tolerance=tolerance,
        ),
        "student_logits": assert_close_float64(
            result.student_logits,
            reference["student_logits"],
            absolute_tolerance=tolerance,
            relative_l2_tolerance=tolerance,
        ),
        "gradients": {},
    }
    for name in ("w1", "b1", "w2", "b2"):
        metrics["gradients"][name] = assert_close_float64(
            getattr(result.gradients, name),
            reference["gradients"][name],
            absolute_tolerance=tolerance,
            relative_l2_tolerance=tolerance,
        )
    metrics["reference_backend"] = reference.get("backend")
    return metrics


def _run_check(checks: list[dict[str, Any]], name: str, function: Callable[[], dict[str, Any] | None]) -> None:
    started = time.perf_counter()
    record: dict[str, Any] = {"name": name, "status": "passed", "duration_seconds": 0.0}
    try:
        detail = function() or {}
        if not isinstance(detail, dict):
            detail = {"value": detail}
        record["details"] = detail
    except Exception as exc:
        record["status"] = "failed"
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["traceback"] = traceback.format_exc(limit=8)
    record["duration_seconds"] = round(time.perf_counter() - started, 6)
    checks.append(record)
    status = "PASS" if record["status"] == "passed" else "FAIL"
    print(f"[{status}] {name} ({record['duration_seconds']:.3f}s)")
    if record["status"] == "failed":
        print(record["error"])


def run_acceptance(*, include_benchmark: bool = True) -> dict[str, Any]:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    checks: list[dict[str, Any]] = []
    scenario = build_adversarial_scenario()
    full_registry = scenario.build_registry(include_pending=True)

    def late_shard_gate() -> dict[str, Any]:
        registry = scenario.build_registry()
        trainer = DistillationTrainer(
            make_student_from_state(scenario),
            registry,
            backend="numpy",
            learning_rate=0.01,
        )
        before = trainer.student.state_dict()
        before_fingerprint = {
            name: float(np.sum(array)) for name, array in before.items()
        }
        blocked = False
        error_message = ""
        try:
            trainer.run_batch(
                "late-before-confirmation",
                scenario.student_order,
                scenario.x_in_student_order,
                temperature=10.0,
                apply_optimizer=False,
            )
        except UnconfirmedTeacherError as exc:
            blocked = True
            error_message = str(exc)
        if not blocked:
            raise AssertionError("pending late teacher shard was consumed before confirmation")
        after = trainer.student.state_dict()
        for name, array in after.items():
            if not np.array_equal(array, before[name]):
                raise AssertionError(f"student parameter {name} changed during blocked late batch")
        registry.confirm(scenario.late_shard_id)
        summary = registry.summary()
        if summary["pending_shards"] != 0 or summary["confirmed_samples"] != len(scenario.sample_ids):
            raise AssertionError(f"unexpected registry summary after confirmation: {summary}")
        return {
            "blocked_error": error_message,
            "parameter_fingerprint_unchanged": before_fingerprint,
            "registry_summary_after_confirm": summary,
        }

    _run_check(checks, "late teacher shard is invisible until confirmed", late_shard_gate)

    parity_by_temperature: dict[str, Any] = {}

    def numerical_parity() -> dict[str, Any]:
        temperature_reports: dict[str, Any] = {}
        for temperature in scenario.temperatures:
            numpy_reference = centralized_numpy_reference(
                scenario, temperature, registry=full_registry
            )
            torch_reference = centralized_torch_reference(
                scenario, temperature, registry=full_registry
            )
            independent_reference = torch_reference or numpy_reference
            backend_reports: dict[str, Any] = {}

            trainer_specs = [
                ("numpy-float64", {"backend": "numpy", "parallel_shards": False}),
                ("native-single-fused", {"backend": "native", "parallel_shards": False}),
                ("native-parallel-shards", {"backend": "auto", "parallel_shards": True}),
            ]
            for backend_name, kwargs in trainer_specs:
                trainer = DistillationTrainer(
                    make_student_from_state(scenario),
                    TeacherRegistry.from_state(full_registry.export_state()),
                    temperature=temperature,
                    **kwargs,
                )
                result = trainer.run_batch(
                    f"parity-{temperature}-{backend_name}",
                    scenario.student_order,
                    scenario.x_in_student_order,
                    temperature=temperature,
                    apply_optimizer=False,
                )
                metrics = _compare_step_result(result, independent_reference)
                backend_reports[backend_name] = {
                    "active_backend": result.backend,
                    "metrics_against_independent_oracle": metrics,
                }
            temperature_reports[str(temperature)] = {
                "oracle_backend": independent_reference["backend"],
                "torch_available": torch_reference is not None,
                "backends": backend_reports,
            }
            parity_by_temperature[str(temperature)] = backend_reports
        return {"temperatures": temperature_reports, "tolerance": TOLERANCE}

    _run_check(checks, "student logits, two-layer gradients, and KD loss match float64 oracle", numerical_parity)

    def identity_reorder() -> dict[str, Any]:
        temperature = 10.0
        main_trainer = DistillationTrainer(
            make_student_from_state(scenario),
            TeacherRegistry.from_state(full_registry.export_state()),
            backend="numpy",
            temperature=temperature,
        )
        main = main_trainer.run_batch(
            "identity-main-order",
            scenario.student_order,
            scenario.x_in_student_order,
            temperature=temperature,
            apply_optimizer=False,
        )

        reversed_order = list(reversed(scenario.student_order))
        reversed_x = np.ascontiguousarray(
            np.stack([scenario.x_by_id[sample_id] for sample_id in reversed_order])
        )
        reordered_registry = TeacherRegistry.from_state(full_registry.export_state())
        reordered_trainer = DistillationTrainer(
            make_student_from_state(scenario),
            reordered_registry,
            backend="numpy",
            temperature=temperature,
        )
        reordered = reordered_trainer.run_batch(
            "identity-reversed-order",
            reversed_order,
            reversed_x,
            temperature=temperature,
            apply_optimizer=False,
        )
        gradient_metrics = {
            "loss": assert_close_float64(
                np.asarray([reordered.loss]),
                np.asarray([main.loss]),
                absolute_tolerance=TOLERANCE,
                relative_l2_tolerance=TOLERANCE,
            ),
            "gradients": {},
        }
        for name in ("w1", "b1", "w2", "b2"):
            gradient_metrics["gradients"][name] = assert_close_float64(
                getattr(reordered.gradients, name),
                getattr(main.gradients, name),
                absolute_tolerance=TOLERANCE,
                relative_l2_tolerance=TOLERANCE,
            )

        original_position = {sample_id: index for index, sample_id in enumerate(scenario.student_order)}
        reversed_position = {sample_id: index for index, sample_id in enumerate(reversed_order)}
        aligned_max_error = 0.0
        for sample_id in scenario.student_order:
            aligned_max_error = max(
                aligned_max_error,
                float(np.max(np.abs(
                    reordered.student_logits[reversed_position[sample_id]]
                    - main.student_logits[original_position[sample_id]]
                ))),
            )
        if aligned_max_error > TOLERANCE:
            raise AssertionError(f"sample/teacher identity alignment error {aligned_max_error}")
        return {
            "row_reordering": "reverse student rows and independent shard row permutations",
            "aligned_student_output_max_abs": aligned_max_error,
            "reordered_batch_metrics": gradient_metrics,
        }

    _run_check(checks, "sample IDs and teacher outputs stay aligned under reordering", identity_reorder)

    def omitted_classes_and_no_clip() -> dict[str, Any]:
        reference = centralized_numpy_reference(scenario, 10.0, registry=full_registry)
        teacher_matrix = reference["teacher_matrix"]
        omitted_count = int(np.sum(np.isneginf(teacher_matrix)))
        expected_omitted = 8 * 4 + 8 * 4 + 8 * 2
        if omitted_count != expected_omitted:
            raise AssertionError(f"expected {expected_omitted} expanded omitted cells, got {omitted_count}")
        teacher_sums = reference["teacher_probs"].sum(axis=1)
        student_sums = reference["student_probs"].sum(axis=1)
        if np.max(np.abs(teacher_sums - 1.0)) > 1e-12:
            raise AssertionError("teacher probabilities do not sum to one")
        if np.max(np.abs(student_sums - 1.0)) > 1e-12:
            raise AssertionError("student probabilities do not sum to one")
        if np.any(reference["teacher_probs"] < 0.0) or np.any(reference["student_probs"] < 0.0):
            raise AssertionError("probability clipping or negative probabilities detected")

        from .numeric import kd_loss_and_logit_gradient

        kd = kd_loss_and_logit_gradient(reference["student_logits"], teacher_matrix, 10.0)
        missing_columns = [2, 5]
        missing_gradient_scale = float(np.max(np.abs(kd.d_student_logits[:, missing_columns])))
        if missing_gradient_scale <= 0.0:
            raise AssertionError("omitted teacher classes do not contribute through student softmax")
        return {
            "expanded_negative_inf_cells": omitted_count,
            "expected_omitted_cells": expected_omitted,
            "probability_sum_max_error": {
                "teacher": float(np.max(np.abs(teacher_sums - 1.0))),
                "student": float(np.max(np.abs(student_sums - 1.0))),
            },
            "omitted_class_student_logit_gradient_max_abs": missing_gradient_scale,
            "probability_clipping_used": False,
        }

    _run_check(checks, "omitted classes expand correctly and probabilities are not clipped", omitted_classes_and_no_clip)

    def empty_shard_equivalence() -> dict[str, Any]:
        without_empty = TeacherRegistry(scenario.num_classes)
        for shard in scenario.confirmed_shards():
            if shard.shard_id == "shard-empty":
                continue
            without_empty.offer(shard)
        with_empty = TeacherRegistry.from_state(full_registry.export_state())
        trainer_without = DistillationTrainer(
            make_student_from_state(scenario), without_empty, backend="numpy", temperature=10.0
        )
        result_without = trainer_without.run_batch(
            "empty-shard-absent", scenario.student_order, scenario.x_in_student_order,
            temperature=10.0, apply_optimizer=False,
        )
        trainer_with = DistillationTrainer(
            make_student_from_state(scenario), with_empty, backend="numpy", temperature=10.0
        )
        result_with = trainer_with.run_batch(
            "empty-shard-present", scenario.student_order, scenario.x_in_student_order,
            temperature=10.0, apply_optimizer=False,
        )
        metrics = _compare_step_result(
            result_with,
            {
                "loss": result_without.loss,
                "student_logits": result_without.student_logits,
                "gradients": result_without.gradients.as_dict(),
            },
        )
        return {
            "empty_shard_count": with_empty.summary()["empty_shards"],
            "equivalence_metrics": metrics,
        }

    _run_check(checks, "empty teacher shard is a no-op and preserves parity", empty_shard_equivalence)

    recovery_details: dict[str, Any] = {}

    def recovery_and_replay() -> dict[str, Any]:
        order = scenario.student_order
        batch0_ids = order[:16]
        batch1_ids = order[16:]
        x0 = np.ascontiguousarray(np.stack([scenario.x_by_id[s] for s in batch0_ids]))
        x1 = np.ascontiguousarray(np.stack([scenario.x_by_id[s] for s in batch1_ids]))

        continuous_registry = TeacherRegistry.from_state(full_registry.export_state())
        continuous = DistillationTrainer(
            make_student_from_state(scenario),
            continuous_registry,
            backend="numpy",
            learning_rate=0.05,
            momentum=0.9,
            temperature=10.0,
        )
        continuous.run_batch("recovery-batch-0", batch0_ids, x0)
        continuous_b1 = continuous.run_batch("recovery-batch-1", batch1_ids, x1)
        continuous_final = continuous.student.state_dict()

        resumed_registry = TeacherRegistry.from_state(full_registry.export_state())
        resumed = DistillationTrainer(
            make_student_from_state(scenario),
            resumed_registry,
            backend="numpy",
            learning_rate=0.05,
            momentum=0.9,
            temperature=10.0,
        )
        resumed.run_batch("recovery-batch-0", batch0_ids, x0)
        with tempfile.TemporaryDirectory(prefix="distill-checkpoint-", dir=ARTIFACT_DIR) as temp_dir:
            checkpoint_path = Path(temp_dir) / "checkpoint"
            resumed.save_checkpoint(checkpoint_path)
            loaded = DistillationTrainer.load_checkpoint(checkpoint_path, backend="numpy")
            replay_receipts = [loaded.registry.offer(shard) for shard in scenario.confirmed_shards()]
            duplicate_replays = sum(1 for receipt in replay_receipts if receipt.duplicate)
            if duplicate_replays != len(scenario.shards):
                raise AssertionError(
                    f"expected {len(scenario.shards)} duplicate teacher replays, got {duplicate_replays}"
                )
            if loaded.registry.summary()["confirmed_samples"] != len(scenario.sample_ids):
                raise AssertionError("teacher replay changed confirmed sample coverage")
            resumed_b1 = loaded.run_batch("recovery-batch-1", batch1_ids, x1)
            b1_metrics = _compare_step_result(
                resumed_b1,
                {
                    "loss": continuous_b1.loss,
                    "student_logits": continuous_b1.student_logits,
                    "gradients": continuous_b1.gradients.as_dict(),
                },
            )
            final_differences = {
                name: float(np.max(np.abs(loaded.student.state_dict()[name] - continuous_final[name])))
                for name in continuous_final
            }
            if max(final_differences.values()) > TOLERANCE:
                raise AssertionError(f"recovery parameter trajectory drift: {final_differences}")
            recovery_details.update(
                {
                    "checkpoint": str(checkpoint_path),
                    "duplicate_teacher_replays": duplicate_replays,
                    "b1_metrics": b1_metrics,
                    "final_parameter_max_abs_difference": final_differences,
                    "restored_step": loaded.step,
                }
            )
        return recovery_details

    _run_check(checks, "checkpoint recovery and idempotent teacher replay preserve trajectory", recovery_and_replay)

    benchmark_summary: dict[str, Any] | None = None
    if include_benchmark:
        def performance_gate() -> dict[str, Any]:
            nonlocal benchmark_summary
            parser = benchmark_module.build_parser()
            args = parser.parse_args([
                "--json-out",
                str(ARTIFACT_DIR / "benchmark-report.json"),
                "--check",
            ])
            report = benchmark_module.run_benchmark(args)
            output = Path(args.json_out)
            output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            benchmark_summary = {
                "speedup_median": report["speedup_median"],
                "speedup_best": report["speedup_min"],
                "speedup_min": report["speedup_min"],
                "baseline_median_ms": report["baseline_full_logits_numpy"]["median_ms"],
                "optimized_median_ms": report["optimized_confirmed_shard_native_parallel"]["median_ms"],
                "rss_overhead_ratio": report["memory"]["rss_overhead_ratio"],
                "gates": report["gates"],
                "report_path": str(output),
            }
            if not report["gates"]["speedup_best_at_least_2"]:
                raise AssertionError(
                    f"best speed gate failed: {report['speedup_min']:.3f}x"
                )
            if not report["gates"]["speedup_median_stable_at_least_1_5"]:
                raise AssertionError(
                    f"median speed stability gate failed: {report['speedup_median']:.3f}x"
                )
            if not report["gates"]["rss_overhead_below_30_percent"]:
                raise AssertionError(
                    f"memory overhead gate failed: {report['memory']['rss_overhead_ratio']:.3%}"
                )
            if not report["gates"]["numerical_parity_1e-6"]:
                raise AssertionError("benchmark parity gate failed")
            return benchmark_summary

        _run_check(checks, "2x throughput and below 30% additional resource gates", performance_gate)

    passed = all(check["status"] == "passed" for check in checks)
    report = {
        "schema": "distill-shard-acceptance-v1",
        "uid": "5-0018",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "passed": passed,
        "tolerance": TOLERANCE,
        "environment": _environment_report(),
        "checks": checks,
        "benchmark": benchmark_summary,
    }
    report_path = ARTIFACT_DIR / "acceptance-report.json"
    report_text = json.dumps(report, ensure_ascii=False, indent=2)
    report_path.write_text(report_text, encoding="utf-8")

    # The platform's final git commit excludes the top-level artifacts directory.
    # Keep a versioned copy of the final evidence next to the source delivery.
    reports_dir = REPO_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "acceptance-report.json").write_text(report_text, encoding="utf-8")
    benchmark_report_path = ARTIFACT_DIR / "benchmark-report.json"
    if include_benchmark and benchmark_report_path.exists():
        benchmark_text = benchmark_report_path.read_text(encoding="utf-8")
        (reports_dir / "benchmark-report.json").write_text(benchmark_text, encoding="utf-8")

    print(f"\nacceptance report: {report_path}")
    print(f"overall: {'PASS' if passed else 'FAIL'} ({sum(c['status'] == 'passed' for c in checks)}/{len(checks)} checks)")
    return report


def main() -> int:
    report = run_acceptance(include_benchmark=("--no-benchmark" not in sys.argv))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
