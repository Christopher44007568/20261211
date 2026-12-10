"""Benchmark the preconditioned shard step against ordinary clipping/SGD."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np

from ._native import kernel_available
from .layout import contiguous_layout
from .matrix import BlockPreconditioner
from .optimizer import OrdinaryClippingPath
from .runtime import ShardRuntime
from .schedules import ConstantSchedule


def make_packed(seed: int, block_count: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    packed = np.empty((block_count, 3), dtype=np.float64)
    packed[:, 0] = rng.uniform(0.8, 2.8, size=block_count)
    packed[:, 2] = rng.uniform(0.8, 2.8, size=block_count)
    packed[:, 1] = (
        rng.uniform(-0.38, 0.38, size=block_count)
        * np.minimum(packed[:, 0], packed[:, 2])
    )
    return packed


def benchmark_step(
    *,
    n_params: int = 1_048_576,
    node_count: int = 4,
    rounds: int = 25,
    warmup: int = 5,
    seed: int = 123,
) -> dict[str, Any]:
    if n_params % 2:
        raise ValueError("n_params must be even for the 2x2 kernel")
    block_count = n_params // 2
    layout = contiguous_layout(n_params, node_count, 2)
    packed = make_packed(seed, block_count)
    rng = np.random.default_rng(seed + 1)
    gradient = rng.normal(size=n_params)
    clip_parameters = rng.normal(size=n_params)
    precond_parameters = clip_parameters.copy()

    # The benchmark compares the processing kernels; the constant schedule is
    # fixed and is not part of either timed path.
    alpha = 0.02
    preconditioner = BlockPreconditioner(layout, packed=packed.copy())
    runtime = ShardRuntime(layout, preconditioner)
    clipper = OrdinaryClippingPath(
        clip_parameters, learning_rate=0.02, max_grad_norm=1.0
    )

    for index in range(warmup):
        clipper.step(gradient, step=index)
        runtime.reconcile(index)
        runtime.apply_update(precond_parameters, gradient, alpha, None)

    clip_times: list[float] = []
    precond_times: list[float] = []
    for index in range(rounds):
        start = time.perf_counter()
        clipper.step(gradient, step=warmup + index)
        clip_times.append(time.perf_counter() - start)

        start = time.perf_counter()
        runtime.reconcile(warmup + index)
        runtime.apply_update(precond_parameters, gradient, alpha, None)
        precond_times.append(time.perf_counter() - start)

    clip_median = statistics.median(clip_times)
    precond_median = statistics.median(precond_times)
    ratio = precond_median / clip_median

    return {
        "n_params": n_params,
        "block_count": block_count,
        "node_count": node_count,
        "rounds": rounds,
        "warmup": warmup,
        "native_kernel": kernel_available(),
        "clip_median_seconds": clip_median,
        "preconditioned_median_seconds": precond_median,
        "clip_min_seconds": min(clip_times),
        "preconditioned_min_seconds": min(precond_times),
        "clip_max_seconds": max(clip_times),
        "preconditioned_max_seconds": max(precond_times),
        "overhead_ratio_preconditioned_over_clip": ratio,
        "throughput_params_per_second_clip": n_params / clip_median,
        "throughput_params_per_second_preconditioned": n_params / precond_median,
        "state_elements": preconditioner.state_elements,
        "state_ratio_to_parameters": preconditioner.state_ratio,
        "performance_gate_ratio_limit": 1.3,
        "performance_gate_passed": bool(ratio <= 1.3),
        "timing_convention": (
            "medians over paired in-process rounds at one thread; the ordinary path "
            "includes L2 norm, clipping coefficient and SGD update, while the "
            "preconditioned path includes shard reconciliation/barrier and four "
            "contiguous fused 2x2 block updates. Optional trajectory direction "
            "capture is measured separately by acceptance numeric checks."
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark blockprecond against clipping/SGD")
    parser.add_argument("--n-params", type=int, default=262_144)
    parser.add_argument("--nodes", type=int, default=4)
    parser.add_argument("--rounds", type=int, default=31)
    parser.add_argument("--warmup", type=int, default=7)
    parser.add_argument("--output", type=str, default="")
    args = parser.parse_args(argv)

    report = benchmark_step(
        n_params=args.n_params,
        node_count=args.nodes,
        rounds=args.rounds,
        warmup=args.warmup,
    )
    text = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
    print(text)
    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + "\n", encoding="utf-8")
    return 0 if report["performance_gate_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
