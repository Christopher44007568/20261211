#!/usr/bin/env python3
"""End-to-end acceptance gate for the parameter-group gradient clipper."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from group_clipper._runtime import ensure_numpy  # noqa: E402

ensure_numpy()

import numpy as np  # noqa: E402

from group_clipper import (  # noqa: E402
    DurableGroupClipper,
    InjectedFault,
    ParamGroup,
    ProcessParallelClipper,
    SerialGroupClipper,
    ThreadGroupClipper,
    process_group,
    stable_group_norm,
)
from group_clipper.core import max_relative_error  # noqa: E402
from group_clipper.scenarios import (  # noqa: E402
    build_groups_for_step,
    build_recovery_fixture,
    load_fixture_arrays,
)

TOLERANCE = 1e-6
SITE_PACKAGES = str(Path(np.__file__).resolve().parents[1])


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
        item = {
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

    @property
    def passed_count(self) -> int:
        return sum(item["passed"] for item in self.checks)

    def write(self, path: Path, extra: dict[str, Any] | None = None) -> None:
        payload: dict[str, Any] = {
            "passed": self.passed,
            "tolerance": TOLERANCE,
            "check_count": len(self.checks),
            "passed_count": self.passed_count,
            "checks": self.checks,
        }
        if extra:
            payload.update(extra)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def clone_group(group: ParamGroup) -> ParamGroup:
    return ParamGroup(
        group_id=group.group_id,
        params=[array.copy() for array in group.params],
        grads=[array.copy() for array in group.grads],
        max_norm=group.max_norm,
        learning_rate=group.learning_rate,
        metadata=dict(group.metadata),
    )


def clone_groups(groups: list[ParamGroup]) -> list[ParamGroup]:
    return [clone_group(group) for group in groups]


def record_error(expected: Any, actual: Any) -> float:
    fields = (
        "pre_gradient_norm",
        "post_gradient_norm",
        "clip_coefficient",
        "parameter_norm_before",
        "update_norm",
        "parameter_norm_after",
    )
    worst = 0.0
    for field in fields:
        expected_value = float(getattr(expected, field))
        actual_value = float(getattr(actual, field))
        scale = max(1e-300, abs(expected_value))
        worst = max(worst, abs(expected_value - actual_value) / scale)
    return worst


def build_acceptance_groups() -> list[ParamGroup]:
    rng = np.random.default_rng(20261211)

    def normal(shape: tuple[int, ...], scale: float) -> np.ndarray:
        return rng.normal(0.0, scale, size=shape).astype(np.float64)

    groups = [
        ParamGroup(
            "tiny-scale-group",
            [normal((3,), 1.0)],
            [normal((3,), 1e-8)],
            max_norm=1e-6,
            learning_rate=0.01,
        ),
        ParamGroup(
            "single-element-group",
            [normal((1,), 0.7)],
            [normal((1,), 40.0)],
            max_norm=2.0,
            learning_rate=0.1,
        ),
        ParamGroup(
            "irregular-group",
            [normal((2,), 1.0), normal((17,), 1.0), normal((137,), 1.0), normal((999,), 1.0)],
            [normal((2,), 2.0), normal((17,), 1.5), normal((137,), 0.08), normal((999,), 0.01)],
            max_norm=0.37,
            learning_rate=0.003,
        ),
        ParamGroup(
            "matrix-group",
            [normal((32, 16), 1.0), normal((128,), 1.0)],
            [normal((32, 16), 0.2), normal((128,), 0.05)],
            max_norm=1.25,
            learning_rate=0.007,
        ),
        ParamGroup(
            "very-low-max-group",
            [normal((2000,), 1.0)],
            [normal((2000,), 3.0)],
            max_norm=1e-3,
            learning_rate=0.02,
        ),
        ParamGroup(
            "very-high-max-group",
            [normal((3000,), 1.0)],
            [normal((3000,), 1e-4)],
            max_norm=100.0,
            learning_rate=0.001,
        ),
        ParamGroup("explicit-empty-group", [], [], max_norm=1.0, learning_rate=0.01),
        ParamGroup(
            "zero-sized-tensor-group",
            [np.zeros(0, dtype=np.float64), np.zeros((2, 0), dtype=np.float64)],
            [np.zeros(0, dtype=np.float64), np.zeros((2, 0), dtype=np.float64)],
            max_norm=1.0,
            learning_rate=0.01,
        ),
    ]
    return groups


def make_schedule(groups: list[ParamGroup], step: int) -> dict[tuple[str, int], np.ndarray]:
    rng = np.random.default_rng(77000 + step)
    schedule: dict[tuple[str, int], np.ndarray] = {}
    for group in groups:
        for index, gradient in enumerate(group.grads):
            if gradient.size == 0:
                schedule[(group.group_id, index)] = gradient.copy()
            else:
                scale = float(10 ** rng.uniform(-9.0, 2.0))
                schedule[(group.group_id, index)] = rng.normal(
                    0.0, scale, size=gradient.shape
                ).astype(np.float64)
    return schedule


def assign_schedule(groups: list[ParamGroup], schedule: dict[tuple[str, int], np.ndarray]) -> None:
    for group in groups:
        group.grads = [
            schedule[(group.group_id, index)].copy() for index in range(len(group.grads))
        ]


def check_extreme_and_empty(report: AcceptanceReport) -> None:
    extreme = np.array([1e-300, -2e-300, 1e-300], dtype=np.float64)
    norm = stable_group_norm([extreme])
    norm_error = abs(norm - 2.4494897427831782e-300) / 2.4494897427831782e-300
    report.check(
        "extreme_1e-300_group_norm",
        norm_error < TOLERANCE,
        f"norm={norm:.18e} relative_error={norm_error:.3e}",
        norm=norm,
        relative_error=norm_error,
    )

    group = ParamGroup(
        "extreme-clip",
        [np.array([1.0, 2.0, 3.0], dtype=np.float64)],
        [extreme.copy()],
        max_norm=1e-301,
        learning_rate=0.01,
    )
    record = process_group(group, 0)
    expected_coefficient = 1e-301 / 2.4494897427831782e-300
    coefficient_error = abs(record.clip_coefficient - expected_coefficient) / expected_coefficient
    post_error = abs(record.post_gradient_norm - 1e-301) / 1e-301
    report.check(
        "extreme_small_norm_clipping",
        coefficient_error < TOLERANCE and post_error < TOLERANCE and record.clipped,
        f"coefficient_error={coefficient_error:.3e} post_norm_error={post_error:.3e}",
        coefficient_error=coefficient_error,
        post_norm_error=post_error,
    )

    empty_record = process_group(ParamGroup("empty", [], [], max_norm=1.0), 0)
    zero_record = process_group(
        ParamGroup(
            "zero-shapes",
            [np.zeros(0), np.zeros((2, 0))],
            [np.zeros(0), np.zeros((2, 0))],
        ),
        0,
    )
    empty_ok = (
        empty_record.pre_gradient_norm == 0.0
        and empty_record.post_gradient_norm == 0.0
        and empty_record.clip_coefficient == 1.0
        and not empty_record.clipped
        and zero_record.parameter_count == 0
        and zero_record.post_gradient_norm == 0.0
    )
    report.check("empty_and_zero_size_groups_are_processed", empty_ok, "records include zero norms")


def check_trajectory_equivalence(report: AcceptanceReport) -> None:
    base = build_acceptance_groups()
    serial_groups = clone_groups(base)
    thread_groups = clone_groups(base)
    process_groups = clone_groups(base)
    thread_runner = ThreadGroupClipper(workers=4)

    worst_parameter_error = 0.0
    worst_record_error = 0.0
    step_count = 8

    with ProcessParallelClipper(workers=4) as process_runner:
        for step in range(step_count):
            schedule = make_schedule(base, step)
            assign_schedule(serial_groups, schedule)
            assign_schedule(thread_groups, schedule)
            assign_schedule(process_groups, schedule)

            serial_records = SerialGroupClipper().step(serial_groups, step)
            thread_records = thread_runner.step(thread_groups, step)
            process_records = process_runner.step(process_groups, step)

            for expected, thread_actual, process_actual in zip(
                serial_records, thread_records, process_records
            ):
                worst_record_error = max(
                    worst_record_error,
                    record_error(expected, thread_actual),
                    record_error(expected, process_actual),
                )

            for serial_group, thread_group, process_group in zip(
                serial_groups, thread_groups, process_groups
            ):
                for serial_parameter, thread_parameter, process_parameter in zip(
                    serial_group.params, thread_group.params, process_group.params
                ):
                    worst_parameter_error = max(
                        worst_parameter_error,
                        max_relative_error(serial_parameter, thread_parameter),
                        max_relative_error(serial_parameter, process_parameter),
                    )

    passed = worst_parameter_error < TOLERANCE and worst_record_error < TOLERANCE
    report.check(
        "cumulative_trajectory_thread_and_process_match_serial",
        passed,
        f"steps={step_count} worst_parameter_error={worst_parameter_error:.3e} "
        f"worst_record_error={worst_record_error:.3e}",
        steps=step_count,
        worst_parameter_error=worst_parameter_error,
        worst_record_error=worst_record_error,
        tolerance=TOLERANCE,
    )


def check_group_scale_identity(report: AcceptanceReport) -> None:
    group_a = ParamGroup(
        "scale-alpha",
        [np.zeros(4)],
        [np.ones(4)],
        max_norm=1.0,
        learning_rate=0.0,
    )
    group_b = ParamGroup(
        "scale-beta",
        [np.zeros(1)],
        [np.array([1000.0])],
        max_norm=10.0,
        learning_rate=0.0,
    )
    records = SerialGroupClipper().step([group_a, group_b], 0)
    record_a, record_b = records

    expected_a_coefficient = 1.0 / 2.0
    expected_b_coefficient = 10.0 / 1000.0
    errors = {
        "a_norm": abs(record_a.pre_gradient_norm - 2.0) / 2.0,
        "a_coef": abs(record_a.clip_coefficient - expected_a_coefficient) / expected_a_coefficient,
        "b_norm": abs(record_b.pre_gradient_norm - 1000.0) / 1000.0,
        "b_coef": abs(record_b.clip_coefficient - expected_b_coefficient) / expected_b_coefficient,
    }
    array_error_a = max_relative_error(group_a.grads[0], np.full(4, 0.5))
    array_error_b = max_relative_error(group_b.grads[0], np.array([10.0]))
    worst = max(*errors.values(), array_error_a, array_error_b)
    passed = worst < TOLERANCE and record_a.group_id != record_b.group_id
    report.check(
        "independent_group_scales_not_mixed",
        passed,
        f"worst_error={worst:.3e} a_coef={record_a.clip_coefficient:.6g} "
        f"b_coef={record_b.clip_coefficient:.6g}",
        worst_error=worst,
        **errors,
    )


def check_concurrent_recovery_isolation(report: AcceptanceReport) -> None:
    try:
        with tempfile.TemporaryDirectory(prefix="group-clipper-concurrent-") as directory:
            a_initial = ParamGroup(
                "recovered-a",
                [np.array([1.0, 2.0, 3.0], dtype=np.float64)],
                [np.array([10.0, 0.0, 0.0], dtype=np.float64)],
                max_norm=1.0,
                learning_rate=0.01,
            )
            b_initial = ParamGroup(
                "concurrent-b",
                [np.array([1.0, 1.0], dtype=np.float64)],
                [np.array([0.001, -0.002], dtype=np.float64)],
                max_norm=10.0,
                learning_rate=0.01,
            )
            baseline_a = clone_group(a_initial)
            baseline_b = clone_group(b_initial)
            SerialGroupClipper().step([baseline_a, baseline_b], 0)

            group_a = clone_group(a_initial)
            group_b = clone_group(b_initial)
            first_clipper = DurableGroupClipper(directory)
            try:
                first_clipper.step_group(group_a, 0, fault_point="after_apply")
            except InjectedFault:
                pass

            barrier = threading.Barrier(2, timeout=10.0)

            def hook(point: str, group: ParamGroup, plan: Any) -> None:
                if point == "after_apply" and group.group_id in {"recovered-a", "concurrent-b"}:
                    barrier.wait()

            clipper = DurableGroupClipper(directory, fault_hook=hook)
            with ThreadPoolExecutor(max_workers=2) as executor:
                future_a = executor.submit(clipper.step_group, group_a, 0)
                future_b = executor.submit(clipper.step_group, group_b, 0)
                record_a = future_a.result()
                record_b = future_b.result()

            error_a = max_relative_error(baseline_a.params[0], group_a.params[0])
            error_b = max_relative_error(baseline_b.params[0], group_b.params[0])
            registry_a = clipper.registry.get(0, "recovered-a")
            registry_b = clipper.registry.get(0, "concurrent-b")
            passed = (
                record_a.replayed
                and not record_b.replayed
                and registry_a is not None
                and registry_b is not None
                and registry_a.pre_gradient_norm == 10.0
                and abs(registry_b.pre_gradient_norm - np.sqrt(5.0) * 1e-3) < 1e-18
                and error_a < TOLERANCE
                and error_b < TOLERANCE
            )
            report.check(
                "recovered_group_concurrent_update_norm_isolation",
                passed,
                f"a_norm={record_a.pre_gradient_norm:.6g} b_norm={record_b.pre_gradient_norm:.6g} "
                f"param_errors=({error_a:.3e},{error_b:.3e})",
                recovered_norm=record_a.pre_gradient_norm,
                concurrent_norm=record_b.pre_gradient_norm,
                parameter_error_a=error_a,
                parameter_error_b=error_b,
            )
    except Exception:
        report.check(
            "recovered_group_concurrent_update_norm_isolation",
            False,
            "exception:\n" + traceback.format_exc(),
        )


def run_cli_command(directory: Path, command: list[str], env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "group_clipper.recovery_cli", *command, "--directory", str(directory)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def check_real_process_recovery(report: AcceptanceReport, env: dict[str, str]) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="group-clipper-recovery-") as temporary:
        directory = Path(temporary)
        init = run_cli_command(directory, ["init"], env)
        if init.returncode != 0:
            report.check("real_process_recovery_scenario", False, init.stderr)
            return {}

        crash = run_cli_command(directory, ["crash-a"], env)
        crash_ok = crash.returncode == 97
        report.check(
            "worker_crash_injected_after_clip",
            crash_ok,
            f"returncode={crash.returncode} expected=97",
            returncode=crash.returncode,
        )

        resume = run_cli_command(directory, ["resume"], env)
        resume_ok = resume.returncode == 0
        report.check(
            "recovery_process_resumes",
            resume_ok,
            resume.stdout.strip() or resume.stderr[-1000:],
        )
        if not resume_ok:
            return {}

        replay = run_cli_command(directory, ["resume"], env)
        replay_ok = replay.returncode == 0
        report.check(
            "recovery_replay_is_idempotent",
            replay_ok,
            replay.stdout.strip() or replay.stderr[-1000:],
        )

        arrays = load_fixture_arrays(directory)
        metadata = json.loads((directory / "groups.json").read_text(encoding="utf-8"))
        reference_groups = build_groups_for_step(directory, arrays, 0)
        reference_clipper = SerialGroupClipper()
        reference_records: list[Any] = []
        for step in range(int(metadata["steps"])):
            if step > 0:
                step_groups = build_groups_for_step(directory, arrays, step)
                for reference_group, step_group in zip(reference_groups, step_groups):
                    reference_group.grads = step_group.grads
            reference_records.extend(reference_clipper.step(reference_groups, step))

        final_archive = np.load(directory / "final.npz", allow_pickle=False)
        worst_parameter_error = 0.0
        for group in reference_groups:
            for index, parameter in enumerate(group.params):
                actual = final_archive[f"param__{group.group_id}__{index}"]
                worst_parameter_error = max(
                    worst_parameter_error, max_relative_error(parameter, actual)
                )

        recovered_records = json.loads((directory / "records.json").read_text(encoding="utf-8"))
        worst_record_error = 0.0
        for expected, actual in zip(reference_records, recovered_records):
            worst_record_error = max(worst_record_error, record_error(expected, _RecordView(actual)))

        events = [
            json.loads(line)
            for line in (directory / "state" / "journal.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        committed_a0 = [
            event
            for event in events
            if event.get("type") == "COMMITTED"
            and event.get("group_id") == "recovered-a"
            and event.get("step") == 0
        ]
        pending_a0 = [
            event
            for event in events
            if event.get("type") == "PREPARED"
            and event.get("group_id") == "recovered-a"
            and event.get("step") == 0
        ]
        no_duplicate_commit = len(committed_a0) == 1 and len(pending_a0) == 1
        passed = (
            replay_ok
            and worst_parameter_error < TOLERANCE
            and worst_record_error < TOLERANCE
            and no_duplicate_commit
            and len(recovered_records) == 9
        )
        report.check(
            "recovered_trajectory_matches_single_machine_without_reclip",
            passed,
            f"worst_parameter_error={worst_parameter_error:.3e} "
            f"worst_record_error={worst_record_error:.3e} committed_a0={len(committed_a0)}",
            worst_parameter_error=worst_parameter_error,
            worst_record_error=worst_record_error,
            committed_a0_count=len(committed_a0),
            prepared_a0_count=len(pending_a0),
            record_count=len(recovered_records),
        )
        return {
            "worst_parameter_error": worst_parameter_error,
            "worst_record_error": worst_record_error,
        }


class _RecordView:
    def __init__(self, data: dict[str, Any]) -> None:
        for key, value in data.items():
            setattr(self, key, value)


def check_benchmark(report: AcceptanceReport, env: dict[str, str]) -> dict[str, Any]:
    output = ROOT / "artifacts" / "benchmark-report.json"
    command = [
        sys.executable,
        str(ROOT / "benchmarks" / "benchmark.py"),
        "--output",
        str(output),
        "--rounds",
        "9",
    ]
    process = subprocess.run(
        command,
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    if process.returncode != 0 or not output.exists():
        report.check(
            "throughput_and_resource_benchmark",
            False,
            (process.stdout + process.stderr)[-2000:],
            returncode=process.returncode,
        )
        return {}

    benchmark = json.loads(output.read_text(encoding="utf-8"))
    speedup = float(benchmark["throughput"]["speedup_median"])
    scratch_ratio = float(benchmark["resources"]["scratch_ratio_to_parameter_count"])
    scratch_byte_ratio = float(
        benchmark["resources"].get("scratch_byte_ratio_to_parameter_storage", scratch_ratio)
    )
    passed = (
        speedup >= 1.6
        and scratch_ratio < 0.20
        and scratch_byte_ratio < 0.20
        and benchmark["status"] == "passed"
    )
    report.check(
        "throughput_1_6x_and_temporary_resource_under_20_percent",
        passed,
        f"speedup_median={speedup:.3f} threshold=1.6 "
        f"scratch_element_ratio={scratch_ratio:.4%} "
        f"scratch_byte_ratio={scratch_byte_ratio:.4%} threshold=20%",
        speedup_median=speedup,
        speedup_min=float(benchmark["throughput"]["speedup_min"]),
        scratch_ratio=scratch_ratio,
        scratch_byte_ratio=scratch_byte_ratio,
        parameter_count=int(benchmark["workload"]["parameter_count"]),
        workers=int(benchmark["workload"]["workers"]),
    )
    return benchmark


def main() -> int:
    report = AcceptanceReport()
    environment = os.environ.copy()
    environment["PYTHONPATH"] = SITE_PACKAGES + os.pathsep + environment.get("PYTHONPATH", "")
    environment.setdefault("OMP_NUM_THREADS", "1")
    environment.setdefault("OPENBLAS_NUM_THREADS", "1")
    environment.setdefault("MKL_NUM_THREADS", "1")
    environment.setdefault("NUMEXPR_NUM_THREADS", "1")

    report.check("numpy_runtime", True, f"numpy={np.__version__} site={SITE_PACKAGES}", numpy_version=np.__version__)
    check_extreme_and_empty(report)
    check_trajectory_equivalence(report)
    check_group_scale_identity(report)
    check_concurrent_recovery_isolation(report)
    recovery_metrics = check_real_process_recovery(report, environment)
    benchmark = check_benchmark(report, environment)

    extra = {
        "benchmark_summary": {
            "speedup_median": benchmark.get("throughput", {}).get("speedup_median"),
            "scratch_ratio": benchmark.get("resources", {}).get("scratch_ratio_to_parameter_count"),
            "report": "artifacts/benchmark-report.json",
        }
        if benchmark
        else None,
        "recovery_metrics": recovery_metrics or None,
    }
    report.write(ROOT / "artifacts" / "acceptance-report.json", extra=extra)
    print(f"\nAcceptance {report.passed_count}/{len(report.checks)} checks passed")
    print(f"Report written to {ROOT / 'artifacts' / 'acceptance-report.json'}")
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
