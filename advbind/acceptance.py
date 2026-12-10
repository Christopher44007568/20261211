"""End-to-end acceptance orchestration for the advbind task."""

from __future__ import annotations

import json
import os
import platform
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from ._runtime import ensure_site_packages

ensure_site_packages()

import torch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = ROOT / "artifacts"
LOG_DIR = ARTIFACTS / "logs"
WORKER_COUNTS = (2, 4, 8)
REPRO_TOLERANCE = 1.0e-7
THROUGHPUT_REQUIRED = 0.75
MEMORY_REQUIRED_RATIO = 1.15

REPRO_WORKLOAD = {
    "samples": 128,
    "input_dim": 16,
    "hidden_dim": 32,
    "classes": 4,
    "epsilon": 0.05,
    "learning_rate": 0.02,
    "microbatch_size": 32,
    "steps": 6,
    "seed": 20261211,
}

PERF_WORKLOAD = {
    "samples": 128,
    "input_dim": 8,
    "hidden_dim": 16,
    "classes": 4,
    "epsilon": 0.05,
    "learning_rate": 0.02,
    "microbatch_size": 32,
    "warmup_steps": 5,
    "measured_steps": 20,
    "repeats": 5,
    "seed": 20261211,
}


def _environment() -> dict[str, str]:
    site_candidates = [
        "/home/hj/.local/lib/python3.12/site-packages",
        str(Path.home() / ".local" / "lib" / "python3.12" / "site-packages"),
    ]
    python_path = [str(ROOT)]
    for candidate in site_candidates:
        if Path(candidate).is_dir() and candidate not in python_path:
            python_path.append(candidate)
    existing = os.environ.get("PYTHONPATH", "")
    if existing:
        python_path.extend(existing.split(os.pathsep))

    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(python_path))
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    return env


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _run_torchrun(arguments: list[str], workers: int, log_name: str, timeout: int = 300) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--nproc_per_node",
        str(workers),
        "--master_addr",
        "127.0.0.1",
        "--master_port",
        str(_free_port()),
        "--redirects=0",
        "--tee=0",
        str(ROOT / "distributed_entry.py"),
        *arguments,
    ]
    log_path = LOG_DIR / log_name
    started = time.perf_counter()
    with log_path.open("w", encoding="utf-8") as log_file:
        process = subprocess.run(
            command,
            cwd=ROOT,
            env=_environment(),
            stdout=log_file,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout,
        )
    elapsed = time.perf_counter() - started
    if process.returncode != 0:
        tail = log_path.read_text(encoding="utf-8", errors="replace")[-6000:]
        raise RuntimeError(
            f"torchrun failed for {log_name} with code {process.returncode} after {elapsed:.1f}s\n{tail}"
        )


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def max_abs_difference(left: Any, right: Any) -> float:
    if isinstance(left, dict) and isinstance(right, dict):
        return max(max_abs_difference(value, right[key]) for key, value in left.items())
    if isinstance(left, list) and isinstance(right, list):
        if len(left) != len(right):
            raise ValueError(f"length mismatch: {len(left)} != {len(right)}")
        if left and isinstance(left[0], list):
            return max(max_abs_difference(a, b) for a, b in zip(left, right))
        return max(abs(float(a) - float(b)) for a, b in zip(left, right))
    return abs(float(left) - float(right))


def _perturbation_amplitude_error(report: dict[str, Any], epsilon: float) -> float:
    worst = 0.0
    for step in report["steps"]:
        delta = step.get("used_delta")
        if delta is None:
            continue
        for row in delta:
            for value in row:
                worst = max(worst, abs(abs(float(value)) - epsilon))
    return worst


def run_reproducibility_artifact() -> dict[str, Any]:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    reports: dict[int, dict[str, Any]] = {}

    for workers in WORKER_COUNTS:
        output = ARTIFACTS / f"repro-w{workers}.json"
        arguments = [
            "verify",
            "--workers",
            str(workers),
            "--steps",
            str(REPRO_WORKLOAD["steps"]),
            "--samples",
            str(REPRO_WORKLOAD["samples"]),
            "--input-dim",
            str(REPRO_WORKLOAD["input_dim"]),
            "--hidden-dim",
            str(REPRO_WORKLOAD["hidden_dim"]),
            "--classes",
            str(REPRO_WORKLOAD["classes"]),
            "--epsilon",
            str(REPRO_WORKLOAD["epsilon"]),
            "--lr",
            str(REPRO_WORKLOAD["learning_rate"]),
            "--microbatch-size",
            str(REPRO_WORKLOAD["microbatch_size"]),
            "--seed",
            str(REPRO_WORKLOAD["seed"]),
            "--algorithm",
            "reuse_fgsm",
            "--run-id",
            f"accept-w{workers}",
            "--output",
            str(output),
        ]
        _run_torchrun(arguments, workers, f"repro-w{workers}.log")
        reports[workers] = _load_json(output)

    repeat_output = ARTIFACTS / "repro-w8-repeat.json"
    repeat_arguments = [
        "verify",
        "--workers",
        "8",
        "--steps",
        str(REPRO_WORKLOAD["steps"]),
        "--samples",
        str(REPRO_WORKLOAD["samples"]),
        "--input-dim",
        str(REPRO_WORKLOAD["input_dim"]),
        "--hidden-dim",
        str(REPRO_WORKLOAD["hidden_dim"]),
        "--classes",
        str(REPRO_WORKLOAD["classes"]),
        "--epsilon",
        str(REPRO_WORKLOAD["epsilon"]),
        "--lr",
        str(REPRO_WORKLOAD["learning_rate"]),
        "--microbatch-size",
        str(REPRO_WORKLOAD["microbatch_size"]),
        "--seed",
        str(REPRO_WORKLOAD["seed"]),
        "--algorithm",
        "reuse_fgsm",
        "--run-id",
        "accept-w8-repeat",
        "--output",
        str(repeat_output),
    ]
    _run_torchrun(repeat_arguments, 8, "repro-w8-repeat.log")
    repeat_report = _load_json(repeat_output)

    comparisons: list[dict[str, Any]] = []
    reference = reports[2]
    for workers in (4, 8):
        candidate = reports[workers]
        step_differences = []
        for step_index, (ref_step, cand_step) in enumerate(
            zip(reference["steps"], candidate["steps"])
        ):
            for key in ("clean_losses", "training_losses", "used_delta", "generated_delta"):
                difference = max_abs_difference(ref_step[key], cand_step[key])
                step_differences.append(
                    {"step": step_index, "field": key, "max_abs_diff": difference}
                )
        comparison = {
            "name": f"w{workers}_vs_w2",
            "final_parameters_max_abs_diff": max_abs_difference(
                reference["final_parameters"], candidate["final_parameters"]
            ),
            "initial_parameters_max_abs_diff": max_abs_difference(
                reference["initial_parameters"], candidate["initial_parameters"]
            ),
            "worst_step_field_max_abs_diff": max(
                item["max_abs_diff"] for item in step_differences
            ),
            "step_fields": step_differences,
            "within_1e-7": True,
        }
        comparison["within_1e-7"] = max(
            comparison["final_parameters_max_abs_diff"],
            comparison["initial_parameters_max_abs_diff"],
            comparison["worst_step_field_max_abs_diff"],
        ) < REPRO_TOLERANCE
        comparisons.append(comparison)

    repeat_comparison = {
        "name": "w8_repeat_vs_w8",
        "final_parameters_max_abs_diff": max_abs_difference(
            reports[8]["final_parameters"], repeat_report["final_parameters"]
        ),
        "initial_parameters_max_abs_diff": max_abs_difference(
            reports[8]["initial_parameters"], repeat_report["initial_parameters"]
        ),
        "worst_step_field_max_abs_diff": max(
            max_abs_difference(ref_step[key], rep_step[key])
            for ref_step, rep_step in zip(reports[8]["steps"], repeat_report["steps"])
            for key in ("clean_losses", "training_losses", "used_delta", "generated_delta")
        ),
    }
    repeat_comparison["within_1e-7"] = max(
        repeat_comparison["final_parameters_max_abs_diff"],
        repeat_comparison["initial_parameters_max_abs_diff"],
        repeat_comparison["worst_step_field_max_abs_diff"],
    ) < REPRO_TOLERANCE
    comparisons.append(repeat_comparison)

    amplitude_errors = {
        f"w{workers}": _perturbation_amplitude_error(report, REPRO_WORKLOAD["epsilon"])
        for workers, report in reports.items()
    }
    amplitude_errors["w8_repeat"] = _perturbation_amplitude_error(
        repeat_report, REPRO_WORKLOAD["epsilon"]
    )

    binding_checks = {
        f"w{workers}": bool(report["binding_ok"]) for workers, report in reports.items()
    }
    binding_checks["w8_repeat"] = bool(repeat_report["binding_ok"])

    all_repro_passed = (
        all(comparison["within_1e-7"] for comparison in comparisons)
        and all(binding_checks.values())
        and all(error <= 1.0e-12 for error in amplitude_errors.values())
    )

    payload = {
        "schema": "advbind-reproducibility-acceptance-v1",
        "tolerance": REPRO_TOLERANCE,
        "workload": REPRO_WORKLOAD,
        "worker_counts": list(WORKER_COUNTS),
        "binding_checks": binding_checks,
        "amplitude_max_abs_error": amplitude_errors,
        "comparisons": comparisons,
        "all_passed": all_repro_passed,
        "reports": {
            f"w{workers}": str(ARTIFACTS / f"repro-w{workers}.json")
            for workers in WORKER_COUNTS
        }
        | {"w8_repeat": str(repeat_output)},
    }
    path = ARTIFACTS / "reproducibility-report.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def run_performance_artifact() -> dict[str, Any]:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    gates: list[dict[str, Any]] = []
    raw: dict[str, dict[str, Any]] = {}

    for workers in WORKER_COUNTS:
        raw[str(workers)] = {}
        for mode in ("normal", "adversarial"):
            output = ARTIFACTS / f"perf-{mode}-w{workers}.json"
            arguments = [
                "benchmark-mode",
                "--mode",
                mode,
                "--workers",
                str(workers),
                "--samples",
                str(PERF_WORKLOAD["samples"]),
                "--input-dim",
                str(PERF_WORKLOAD["input_dim"]),
                "--hidden-dim",
                str(PERF_WORKLOAD["hidden_dim"]),
                "--classes",
                str(PERF_WORKLOAD["classes"]),
                "--epsilon",
                str(PERF_WORKLOAD["epsilon"]),
                "--lr",
                str(PERF_WORKLOAD["learning_rate"]),
                "--microbatch-size",
                str(PERF_WORKLOAD["microbatch_size"]),
                "--seed",
                str(PERF_WORKLOAD["seed"]),
                "--warmup-steps",
                str(PERF_WORKLOAD["warmup_steps"]),
                "--measured-steps",
                str(PERF_WORKLOAD["measured_steps"]),
                "--repeats",
                str(PERF_WORKLOAD["repeats"]),
                "--output",
                str(output),
            ]
            _run_torchrun(arguments, workers, f"perf-{mode}-w{workers}.log", timeout=240)
            report = _load_json(output)
            raw[str(workers)][mode] = report

        normal = raw[str(workers)]["normal"]
        adversarial = raw[str(workers)]["adversarial"]
        throughput_ratio = float(
            adversarial["samples_per_hour"] / normal["samples_per_hour"]
        )
        memory_ratio = float(
            adversarial["max_worker_peak_rss_kib"]
            / normal["max_worker_peak_rss_kib"]
        )
        gate = {
            "workers": workers,
            "normal_samples_per_hour": normal["samples_per_hour"],
            "adversarial_samples_per_hour": adversarial["samples_per_hour"],
            "throughput_ratio": throughput_ratio,
            "required_throughput_ratio": THROUGHPUT_REQUIRED,
            "throughput_passed": throughput_ratio >= THROUGHPUT_REQUIRED,
            "normal_max_worker_rss_kib": normal["max_worker_peak_rss_kib"],
            "adversarial_max_worker_rss_kib": adversarial["max_worker_peak_rss_kib"],
            "memory_ratio_rss": memory_ratio,
            "required_memory_ratio": MEMORY_REQUIRED_RATIO,
            "memory_passed": memory_ratio <= MEMORY_REQUIRED_RATIO,
            "binding_passed": bool(normal["binding_ok"] and adversarial["binding_ok"]),
            "normal_step_seconds_median": normal["step_seconds_median"],
            "adversarial_step_seconds_median": adversarial["step_seconds_median"],
            "passed": False,
        }
        gate["passed"] = (
            gate["throughput_passed"] and gate["memory_passed"] and gate["binding_passed"]
        )
        gates.append(gate)

    payload = {
        "schema": "advbind-performance-acceptance-v1",
        "workload": PERF_WORKLOAD,
        "metric": "samples_per_hour = completed samples / summed measured step seconds * 3600",
        "memory_metric": "max worker ru_maxrss KiB ratio; CUDA max allocated is used when available",
        "worker_counts": list(WORKER_COUNTS),
        "gates": gates,
        "worst_throughput_ratio": min(gate["throughput_ratio"] for gate in gates),
        "worst_memory_ratio_rss": max(gate["memory_ratio_rss"] for gate in gates),
        "all_passed": all(gate["passed"] for gate in gates),
        "raw_reports": {
            str(workers): {
                mode: str(ARTIFACTS / f"perf-{mode}-w{workers}.json")
                for mode in ("normal", "adversarial")
            }
            for workers in WORKER_COUNTS
        },
    }
    path = ARTIFACTS / "performance-report.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def run_acceptance() -> dict[str, Any]:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    started = time.time()
    print("=== advbind reproducibility and binding acceptance ===", flush=True)
    reproducibility = run_reproducibility_artifact()
    print(
        f"reproducibility passed={reproducibility['all_passed']} "
        f"worst comparisons={[c['worst_step_field_max_abs_diff'] for c in reproducibility['comparisons']]}",
        flush=True,
    )

    print("=== advbind throughput and memory acceptance ===", flush=True)
    performance = run_performance_artifact()
    print(
        f"performance passed={performance['all_passed']} "
        f"worst_throughput_ratio={performance['worst_throughput_ratio']:.6f} "
        f"worst_memory_ratio={performance['worst_memory_ratio_rss']:.6f}",
        flush=True,
    )

    payload = {
        "schema": "advbind-acceptance-report-v1",
        "generated_at_unix": started,
        "elapsed_seconds": time.time() - started,
        "environment": {
            "python": sys.version.split()[0],
            "executable": sys.executable,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "cpu_count": os.cpu_count(),
            "torch_version": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
        },
        "thresholds": {
            "repro_max_abs_diff": REPRO_TOLERANCE,
            "throughput_ratio": THROUGHPUT_REQUIRED,
            "memory_ratio": MEMORY_REQUIRED_RATIO,
        },
        "reproducibility": {
            "all_passed": reproducibility["all_passed"],
            "path": str(ARTIFACTS / "reproducibility-report.json"),
        },
        "performance": {
            "all_passed": performance["all_passed"],
            "worst_throughput_ratio": performance["worst_throughput_ratio"],
            "worst_memory_ratio_rss": performance["worst_memory_ratio_rss"],
            "path": str(ARTIFACTS / "performance-report.json"),
        },
        "all_passed": reproducibility["all_passed"] and performance["all_passed"],
    }
    path = ARTIFACTS / "acceptance-report.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {path}", flush=True)
    return payload


def main() -> int:
    try:
        report = run_acceptance()
    except Exception as exc:  # noqa: BLE001 - acceptance CLI must report failure
        print(f"ACCEPTANCE FAILED: {exc}", file=sys.stderr)
        return 1
    if not report["all_passed"]:
        print("ACCEPTANCE GATES FAILED", file=sys.stderr)
        return 1
    print("ALL ADV BIND, REPRODUCIBILITY, THROUGHPUT AND MEMORY GATES PASSED")
    return 0
