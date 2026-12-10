"""Timing, numerical parity and peak-resource gates."""

from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

import torch

from .core import (
    GradientPenaltyResult,
    gradient_penalty,
    stepwise_gradient_penalty,
)
from .interpolation import canonical_alpha
from .models import MLPCritic

DEFAULT_BATCH_SIZE = 128
DEFAULT_INPUT_DIM = 64
DEFAULT_HIDDEN_SIZES = (128, 128)
DEFAULT_SEED = 20261211
MEMORY_BATCH_SIZE = 512
MEMORY_INPUT_DIM = 128
MEMORY_HIDDEN_SIZES = (256, 256)
MEMORY_CHUNK_SIZE = 32
REQUIRED_SPEEDUP = 1.6
REQUIRED_RELATIVE_ERROR = 1e-6
REQUIRED_MEMORY_RATIO = 2.0


def max_relative_error(
    actual: torch.Tensor,
    expected: torch.Tensor,
    epsilon: float = 1e-12,
) -> float:
    denominator = expected.detach().abs().clamp_min(epsilon)
    return float(
        ((actual.detach() - expected.detach()).abs() / denominator).max().item()
    )


def _median(values: list[float]) -> float:
    return sorted(values)[len(values) // 2]


def build_workload(
    batch_size: int = DEFAULT_BATCH_SIZE,
    input_dim: int = DEFAULT_INPUT_DIM,
    hidden_sizes: tuple[int, ...] = DEFAULT_HIDDEN_SIZES,
    dtype: torch.dtype = torch.float64,
    seed: int = DEFAULT_SEED,
) -> tuple[MLPCritic, torch.Tensor, torch.Tensor, torch.Tensor]:
    torch.manual_seed(seed)
    model = MLPCritic(input_dim, hidden_sizes).to(dtype=dtype)
    real = torch.randn(batch_size, input_dim, dtype=dtype)
    fake = torch.randn(batch_size, input_dim, dtype=dtype)
    alpha = canonical_alpha(batch_size, seed + 17, dtype=dtype)
    return model, real, fake, alpha


def _time_call(
    function: Callable[[], GradientPenaltyResult],
    rounds: int,
    warmup: int,
) -> tuple[float, list[float], GradientPenaltyResult]:
    result = None
    for _ in range(warmup):
        result = function()
    timings: list[float] = []
    for _ in range(rounds):
        start = time.perf_counter()
        result = function()
        timings.append(time.perf_counter() - start)
    assert result is not None
    return _median(timings), timings, result


def measure_performance(
    batch_size: int = DEFAULT_BATCH_SIZE,
    input_dim: int = DEFAULT_INPUT_DIM,
    hidden_sizes: tuple[int, ...] = DEFAULT_HIDDEN_SIZES,
    dtype: torch.dtype = torch.float64,
    rounds: int = 7,
    warmup: int = 2,
    chunk_size: int = 32,
    threads: int | None = 8,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    if threads is not None:
        torch.set_num_threads(threads)
    model, real, fake, alpha = build_workload(
        batch_size,
        input_dim,
        hidden_sizes,
        dtype,
        seed,
    )

    def run_fast() -> GradientPenaltyResult:
        return gradient_penalty(
            model,
            real,
            fake,
            alpha=alpha,
            coefficient=1.0,
            target=1.0,
            chunk_size=chunk_size,
            precision=dtype,
        )

    def run_stepwise() -> GradientPenaltyResult:
        return stepwise_gradient_penalty(
            model,
            real,
            fake,
            alpha=alpha,
            coefficient=1.0,
            target=1.0,
            precision=dtype,
        )

    fast_median, fast_timings, fast_result = _time_call(run_fast, rounds, warmup)
    baseline_median, baseline_timings, baseline_result = _time_call(
        run_stepwise,
        rounds,
        warmup,
    )

    penalty_error = max_relative_error(
        fast_result.penalty,
        baseline_result.penalty,
    )
    input_error = max_relative_error(
        fast_result.input_gradients,
        baseline_result.input_gradients,
    )
    parameter_errors = [
        max_relative_error(actual, expected)
        for actual, expected in zip(
            fast_result.parameter_gradients,
            baseline_result.parameter_gradients,
        )
    ]
    parameter_error = max(parameter_errors or [0.0])
    worst_error = max(penalty_error, input_error, parameter_error)
    speedup = baseline_median / fast_median

    return {
        "workload": {
            "batch_size": batch_size,
            "input_dim": input_dim,
            "hidden_sizes": list(hidden_sizes),
            "dtype": str(dtype).replace("torch.", ""),
            "chunk_size": chunk_size,
            "threads": torch.get_num_threads(),
            "seed": seed,
        },
        "rounds": rounds,
        "warmup": warmup,
        "fast_median_seconds": fast_median,
        "stepwise_median_seconds": baseline_median,
        "fast_timings_seconds": fast_timings,
        "stepwise_timings_seconds": baseline_timings,
        "speedup": speedup,
        "required_speedup": REQUIRED_SPEEDUP,
        "penalty_relative_error": penalty_error,
        "input_gradient_relative_error": input_error,
        "parameter_gradient_relative_error": parameter_error,
        "worst_relative_error": worst_error,
        "required_relative_error": REQUIRED_RELATIVE_ERROR,
        "speed_gate_passed": speedup >= REQUIRED_SPEEDUP,
        "accuracy_gate_passed": worst_error < REQUIRED_RELATIVE_ERROR,
    }


def _memory_child_main(mode: str, arguments: argparse.Namespace) -> int:
    dtype = getattr(torch, arguments.dtype)
    model, real, fake, alpha = build_workload(
        arguments.batch_size,
        arguments.input_dim,
        tuple(arguments.hidden_sizes),
        dtype,
        arguments.seed,
    )
    if mode == "fast":
        gradient_penalty(
            model,
            real,
            fake,
            alpha=alpha,
            chunk_size=arguments.chunk_size,
            precision=dtype,
        )
    elif mode == "full":
        gradient_penalty(
            model,
            real,
            fake,
            alpha=alpha,
            chunk_size=arguments.batch_size,
            precision=dtype,
        )
    elif mode == "stepwise":
        stepwise_gradient_penalty(
            model,
            real,
            fake,
            alpha=alpha,
            precision=dtype,
        )
    else:
        raise ValueError(mode)

    peak_rss_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    print(
        "GP_MEMORY_JSON "
        + json.dumps({"mode": mode, "peak_rss_kib": peak_rss_kib})
    )
    return 0


def measure_memory_ratio(
    batch_size: int = MEMORY_BATCH_SIZE,
    input_dim: int = MEMORY_INPUT_DIM,
    hidden_sizes: tuple[int, ...] = MEMORY_HIDDEN_SIZES,
    dtype: torch.dtype = torch.float64,
    chunk_size: int = MEMORY_CHUNK_SIZE,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    dtype_name = str(dtype).replace("torch.", "")
    common_args = [
        sys.executable,
        "-m",
        "gradient_penalty.benchmark",
        "--memory-worker",
        "--batch-size",
        str(batch_size),
        "--input-dim",
        str(input_dim),
        "--hidden-sizes",
        *[str(value) for value in hidden_sizes],
        "--dtype",
        dtype_name,
        "--chunk-size",
        str(chunk_size),
        "--seed",
        str(seed),
    ]
    measurements: dict[str, int] = {}
    for mode in ("fast", "full"):
        command = common_args + ["--mode", mode]
        completed = subprocess.run(
            command,
            cwd=Path(__file__).resolve().parents[1],
            text=True,
            capture_output=True,
            check=False,
            env=os.environ.copy(),
        )
        if completed.returncode != 0:
            raise RuntimeError(
                f"memory worker {mode} failed: {completed.stderr[-2000:]}"
            )
        marker = [
            line
            for line in completed.stdout.splitlines()
            if line.startswith("GP_MEMORY_JSON ")
        ][-1]
        payload = json.loads(marker.removeprefix("GP_MEMORY_JSON "))
        measurements[mode] = int(payload["peak_rss_kib"])

    ratio = measurements["fast"] / measurements["full"]
    return {
        "fast_peak_rss_kib": measurements["fast"],
        "full_graph_peak_rss_kib": measurements["full"],
        "memory_ratio": ratio,
        "required_memory_ratio": REQUIRED_MEMORY_RATIO,
        "memory_gate_passed": ratio < REQUIRED_MEMORY_RATIO,
        "measurement": "child-process VmHWM via resource.ru_maxrss",
    }


def benchmark_report(
    output_path: str | Path | None = None,
    *,
    check: bool = False,
    include_memory: bool = True,
    performance_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    performance = measure_performance(**(performance_kwargs or {}))
    report: dict[str, Any] = {"performance": performance}
    if include_memory:
        report["memory"] = measure_memory_ratio()
    report["gates_passed"] = bool(
        performance["speed_gate_passed"]
        and performance["accuracy_gate_passed"]
        and (
            "memory" not in report
            or report["memory"]["memory_gate_passed"]
        )
    )

    if output_path is not None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("Gradient penalty benchmark")
    print(f"  workload            : {performance['workload']}")
    print(f"  fast median         : {performance['fast_median_seconds'] * 1000:.3f} ms")
    print(
        "  stepwise median     : "
        f"{performance['stepwise_median_seconds'] * 1000:.3f} ms"
    )
    print(f"  speedup             : {performance['speedup']:.3f}x (gate >= {REQUIRED_SPEEDUP})")
    print(
        "  worst rel error     : "
        f"{performance['worst_relative_error']:.3e} (gate < {REQUIRED_RELATIVE_ERROR:g})"
    )
    if "memory" in report:
        memory = report["memory"]
        print(
            "  RSS ratio fast/full : "
            f"{memory['memory_ratio']:.3f} (gate < {REQUIRED_MEMORY_RATIO:g})"
        )
    print(f"  gates               : {'PASS' if report['gates_passed'] else 'FAIL'}")

    if check and not report["gates_passed"]:
        raise SystemExit(1)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Gradient-penalty benchmark gate")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--input-dim", type=int, default=DEFAULT_INPUT_DIM)
    parser.add_argument("--hidden-sizes", type=int, nargs="+", default=list(DEFAULT_HIDDEN_SIZES))
    parser.add_argument("--dtype", choices=["float64", "float32", "float16", "bfloat16"], default="float64")
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--chunk-size", type=int, default=32)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output", type=str, default="artifacts/benchmark-report.json")
    parser.add_argument("--no-memory", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--memory-worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--mode", choices=["fast", "full", "stepwise"], default="fast")
    args = parser.parse_args(argv)

    if args.memory_worker:
        return _memory_child_main(args.mode, args)

    performance_kwargs = {
        "batch_size": args.batch_size,
        "input_dim": args.input_dim,
        "hidden_sizes": tuple(args.hidden_sizes),
        "dtype": getattr(torch, args.dtype),
        "rounds": args.rounds,
        "warmup": args.warmup,
        "chunk_size": args.chunk_size,
        "threads": args.threads,
        "seed": args.seed,
    }
    report = benchmark_report(
        args.output,
        check=args.check,
        include_memory=not args.no_memory,
        performance_kwargs=performance_kwargs,
    )
    return 0 if report["gates_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
