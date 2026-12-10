"""Paired throughput and memory benchmark for the full-logits baseline.

The baseline is the dense float64 full-logits path with NumPy/BLAS matrix
products and explicit KD backward.  The optimized path routes confirmed teacher
rows into shard groups and executes the same float64 kernel concurrently with
one worker thread per group, followed by deterministic weighted reduction.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from .native import NativeKDKernel
from .numeric import kd_loss_and_logit_gradient
from .parallel import even_index_groups, parallel_native_kd_step


def make_workload(
    samples: int = 8192,
    input_dim: int = 128,
    hidden_dim: int = 256,
    num_classes: int = 64,
    seed: int = 50018,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = np.ascontiguousarray(rng.normal(size=(samples, input_dim)), dtype=np.float64)
    w1 = np.ascontiguousarray(
        rng.normal(size=(input_dim, hidden_dim)) / np.sqrt(input_dim), dtype=np.float64
    )
    b1 = np.zeros(hidden_dim, dtype=np.float64)
    w2 = np.ascontiguousarray(
        rng.normal(size=(hidden_dim, num_classes)) / np.sqrt(hidden_dim), dtype=np.float64
    )
    b2 = np.zeros(num_classes, dtype=np.float64)
    teacher = np.ascontiguousarray(
        rng.normal(loc=0.0, scale=2.0, size=(samples, num_classes)), dtype=np.float64
    )
    return {"x": x, "w1": w1, "b1": b1, "w2": w2, "b2": b2, "teacher": teacher}


def full_logits_numpy_step(data: dict[str, np.ndarray], temperature: float = 10.0) -> dict[str, Any]:
    x, w1, b1, w2, b2 = data["x"], data["w1"], data["b1"], data["w2"], data["b2"]
    teacher = data["teacher"]
    z1 = x @ w1 + b1
    activation = np.maximum(z1, 0.0)
    student_logits = activation @ w2 + b2
    kd = kd_loss_and_logit_gradient(student_logits, teacher, temperature)
    d_logits = kd.d_student_logits
    grad_w2 = activation.T @ d_logits
    grad_b2 = d_logits.sum(axis=0)
    d_activation = d_logits @ w2.T
    d_z1 = d_activation * (z1 > 0.0)
    grad_w1 = x.T @ d_z1
    grad_b1 = d_z1.sum(axis=0)
    return {
        "loss": kd.loss,
        "student_logits": student_logits,
        "gradients": {"w1": grad_w1, "b1": grad_b1, "w2": grad_w2, "b2": grad_b2},
    }


def optimized_shard_step(
    kernel: NativeKDKernel,
    data: dict[str, np.ndarray],
    temperature: float,
    *,
    group_count: int,
    worker_count: int,
    index_groups: list[np.ndarray] | None = None,
) -> dict[str, Any]:
    groups = index_groups or even_index_groups(data["x"].shape[0], group_count)
    return parallel_native_kd_step(
        kernel,
        data["x"],
        data["w1"],
        data["b1"],
        data["w2"],
        data["b2"],
        data["teacher"],
        temperature,
        groups,
        max_workers=worker_count,
    )


def _timed(fn, rounds: int, warmup: int) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    durations: list[float] = []
    for _ in range(rounds):
        start = time.perf_counter()
        fn()
        durations.append((time.perf_counter() - start) * 1000.0)
    return {
        "median_ms": float(statistics.median(durations)),
        "mean_ms": float(statistics.mean(durations)),
        "min_ms": float(min(durations)),
        "max_ms": float(max(durations)),
        "rounds": rounds,
    }


def _worker_main(mode: str, samples: int, input_dim: int, hidden_dim: int, num_classes: int,
                group_count: int, worker_count: int, rounds: int) -> int:
    data = make_workload(samples, input_dim, hidden_dim, num_classes)
    temperature = 10.0
    if mode == "baseline":
        for _ in range(3):
            full_logits_numpy_step(data, temperature)
        for _ in range(rounds):
            full_logits_numpy_step(data, temperature)
    elif mode == "optimized":
        kernel = NativeKDKernel()
        groups = even_index_groups(samples, group_count)
        for _ in range(3):
            optimized_shard_step(
                kernel, data, temperature,
                group_count=group_count, worker_count=worker_count, index_groups=groups,
            )
        for _ in range(rounds):
            optimized_shard_step(
                kernel, data, temperature,
                group_count=group_count, worker_count=worker_count, index_groups=groups,
            )
    else:
        raise SystemExit(f"unknown worker mode {mode}")

    peak_rss_kb = _current_peak_rss_kb()
    print("WORKER_RESULT " + json.dumps({"mode": mode, "peak_rss_kb": peak_rss_kb}))
    return 0


def _current_peak_rss_kb() -> int:
    """Read process high-water RSS from procfs, with rusage fallback."""

    try:
        status = Path("/proc/self/status").read_text(encoding="utf-8")
        for line in status.splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1])
    except (OSError, ValueError):
        pass
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def _measure_peak_rss(mode: str, args: argparse.Namespace) -> int:
    command = [
        sys.executable,
        "-m",
        "distill_shard.benchmark",
        "--worker",
        mode,
        "--samples",
        str(args.samples),
        "--input-dim",
        str(args.input_dim),
        "--hidden-dim",
        str(args.hidden_dim),
        "--num-classes",
        str(args.num_classes),
        "--group-count",
        str(args.group_count),
        "--worker-count",
        str(args.worker_count),
        "--worker-rounds",
        "10",
    ]
    environment = os.environ.copy()
    environment["PYTHONUNBUFFERED"] = "1"
    completed = subprocess.run(
        command,
        cwd=str(Path(__file__).resolve().parents[1]),
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(f"memory worker {mode} failed: {completed.stderr[-4000:]}")
    for line in reversed(completed.stdout.splitlines()):
        if line.startswith("WORKER_RESULT "):
            return int(json.loads(line[len("WORKER_RESULT "):])["peak_rss_kb"])
    raise RuntimeError(f"memory worker {mode} did not report RSS: {completed.stdout[-2000:]}")


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    data = make_workload(
        args.samples, args.input_dim, args.hidden_dim, args.num_classes, seed=args.seed
    )
    kernel = NativeKDKernel()
    groups = even_index_groups(args.samples, args.group_count)
    temperature = 10.0

    baseline_once = full_logits_numpy_step(data, temperature)
    optimized_once = optimized_shard_step(
        kernel, data, temperature,
        group_count=args.group_count,
        worker_count=args.worker_count,
        index_groups=groups,
    )
    parity = {
        "loss_abs": abs(baseline_once["loss"] - optimized_once["loss"]),
        "logits_max_abs": float(
            np.max(np.abs(baseline_once["student_logits"] - optimized_once["student_logits"]))
        ),
        "gradients_max_abs": {
            name: float(np.max(np.abs(
                baseline_once["gradients"][name] - optimized_once["gradients"][name]
            )))
            for name in baseline_once["gradients"]
        },
    }

    def baseline_call() -> None:
        full_logits_numpy_step(data, temperature)

    def optimized_call() -> None:
        optimized_shard_step(
            kernel, data, temperature,
            group_count=args.group_count,
            worker_count=args.worker_count,
            index_groups=groups,
        )

    for _ in range(args.warmup):
        baseline_call()
        optimized_call()

    baseline_times: list[float] = []
    optimized_times: list[float] = []
    for round_index in range(args.rounds):
        if round_index % 2 == 0:
            start = time.perf_counter(); baseline_call(); baseline_times.append((time.perf_counter() - start) * 1000)
            start = time.perf_counter(); optimized_call(); optimized_times.append((time.perf_counter() - start) * 1000)
        else:
            start = time.perf_counter(); optimized_call(); optimized_times.append((time.perf_counter() - start) * 1000)
            start = time.perf_counter(); baseline_call(); baseline_times.append((time.perf_counter() - start) * 1000)

    baseline_median = statistics.median(baseline_times)
    optimized_median = statistics.median(optimized_times)
    baseline_min = min(baseline_times)
    optimized_min = min(optimized_times)
    speedup_median = baseline_median / optimized_median
    speedup_min = baseline_min / optimized_min

    baseline_rss_kb = _measure_peak_rss("baseline", args) if args.measure_memory else None
    optimized_rss_kb = _measure_peak_rss("optimized", args) if args.measure_memory else None
    rss_overhead_ratio = None
    if baseline_rss_kb and optimized_rss_kb:
        rss_overhead_ratio = max(0.0, optimized_rss_kb - baseline_rss_kb) / baseline_rss_kb

    native_workspace_bytes = int(
        args.samples * args.hidden_dim * 3 * 8
        + args.samples * args.num_classes * 4 * 8
    )
    input_and_parameter_bytes = int(
        args.samples * args.input_dim * 8
        + args.samples * args.num_classes * 8
        + (args.input_dim * args.hidden_dim + args.hidden_dim * args.num_classes) * 8
    )

    report: dict[str, Any] = {
        "schema": "distill-shard-benchmark-v1",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "numpy": np.__version__,
            "native_version": kernel.version,
            "thread_env": {
                key: os.environ.get(key)
                for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
            },
        },
        "workload": {
            "samples": args.samples,
            "input_dim": args.input_dim,
            "hidden_dim": args.hidden_dim,
            "num_classes": args.num_classes,
            "temperature": temperature,
            "group_count": len(groups),
            "worker_count": args.worker_count,
            "rounds": args.rounds,
            "warmup": args.warmup,
            "seed": args.seed,
        },
        "baseline_full_logits_numpy": {
            "median_ms": baseline_median,
            "mean_ms": statistics.mean(baseline_times),
            "min_ms": baseline_min,
            "samples_per_second_median": args.samples / (baseline_median / 1000.0),
        },
        "optimized_confirmed_shard_native_parallel": {
            "median_ms": optimized_median,
            "mean_ms": statistics.mean(optimized_times),
            "min_ms": optimized_min,
            "samples_per_second_median": args.samples / (optimized_median / 1000.0),
            "native_workspace_bytes_estimate": native_workspace_bytes,
        },
        "speedup_median": speedup_median,
        "speedup_min": speedup_min,
        "throughput_ratio_median": (args.samples / (optimized_median / 1000.0))
        / (args.samples / (baseline_median / 1000.0)),
        "memory": {
            "baseline_peak_rss_kb": baseline_rss_kb,
            "optimized_peak_rss_kb": optimized_rss_kb,
            "rss_overhead_ratio": rss_overhead_ratio,
            "input_and_parameter_bytes": input_and_parameter_bytes,
            "native_workspace_bytes_estimate": native_workspace_bytes,
            "workspace_overhead_ratio_vs_inputs": native_workspace_bytes / input_and_parameter_bytes,
            "gate_threshold": 0.30,
        },
        "parity": parity,
        "gates": {
            "speedup_median_at_least_2": bool(speedup_median >= 2.0),
            "speedup_best_at_least_2": bool(speedup_min >= 2.0),
            "speedup_median_stable_at_least_1_5": bool(speedup_median >= 1.5),
            "rss_overhead_below_30_percent": bool(
                rss_overhead_ratio is not None and rss_overhead_ratio < 0.30
            ),
            "numerical_parity_1e-6": bool(
                parity["loss_abs"] <= 1e-6
                and parity["logits_max_abs"] <= 1e-6
                and all(value <= 1e-6 for value in parity["gradients_max_abs"].values())
            ),
        },
    }
    required_gates = [
        report["gates"]["speedup_best_at_least_2"],
        report["gates"]["speedup_median_stable_at_least_1_5"],
        report["gates"]["numerical_parity_1e-6"],
    ]
    if args.measure_memory:
        required_gates.append(report["gates"]["rss_overhead_below_30_percent"])
    report["passed"] = all(required_gates)
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Benchmark the sharded distillation path")
    parser.add_argument("--samples", type=int, default=8192)
    parser.add_argument("--input-dim", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--num-classes", type=int, default=64)
    parser.add_argument("--group-count", type=int, default=8)
    parser.add_argument("--worker-count", type=int, default=8)
    parser.add_argument("--rounds", type=int, default=31)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--seed", type=int, default=50018)
    parser.add_argument("--json-out", type=str, default="artifacts/benchmark-report.json")
    parser.add_argument("--check", action="store_true", help="exit nonzero when gates fail")
    parser.add_argument("--measure-memory", action="store_true", default=True)
    parser.add_argument("--no-measure-memory", dest="measure_memory", action="store_false")
    parser.add_argument("--worker", choices=["baseline", "optimized"], default=None)
    parser.add_argument("--worker-rounds", type=int, default=10)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.worker is not None:
        return _worker_main(
            args.worker, args.samples, args.input_dim, args.hidden_dim, args.num_classes,
            args.group_count, args.worker_count, args.worker_rounds,
        )

    report = run_benchmark(args)
    output_path = Path(args.json_out)
    if not output_path.is_absolute():
        output_path = Path.cwd() / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"baseline median: {report['baseline_full_logits_numpy']['median_ms']:.3f} ms")
    print(f"optimized median: {report['optimized_confirmed_shard_native_parallel']['median_ms']:.3f} ms")
    print(f"speedup median: {report['speedup_median']:.3f}x (min {report['speedup_min']:.3f}x)")
    if report["memory"]["rss_overhead_ratio"] is not None:
        print(
            "RSS overhead: "
            f"{report['memory']['rss_overhead_ratio']:.2%} "
            f"({report['memory']['baseline_peak_rss_kb']} -> "
            f"{report['memory']['optimized_peak_rss_kb']} KiB)"
        )
    print(f"parity max errors: {report['parity']['gradients_max_abs']}")
    print(f"report: {output_path}")
    print(
        "best speedup: "
        f"{report['speedup_min']:.3f}x; median speedup: {report['speedup_median']:.3f}x"
    )
    if args.check and not report["passed"]:
        print("BENCHMARK GATE FAILED", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
