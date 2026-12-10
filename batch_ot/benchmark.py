"""Throughput and memory benchmark for the sharded allocator.

The baseline is the direct full pairwise pipeline: build the complete
``N x M`` float64 cost matrix and solve the complete transportation LP.
The optimized path uses blocked feature costs and sparse column generation.
"""

from __future__ import annotations

import argparse
import json
import resource
import time
import tracemalloc
from dataclasses import asdict, dataclass
from typing import Any, Callable

import numpy as np

from .api import allocate_features
from .costs import MaskedFeatureCost
from .reference import full_batch_transport


DEFAULT_N_A = 960
DEFAULT_N_B = 720
DEFAULT_D = 32
DEFAULT_MISSING_PROBABILITY = 0.15
DEFAULT_SEED = 20261211
SHARDED_BLOCK_ROWS = 96
# Cost, common-count, and one squared-norm block are simultaneously live in
# the blocked masked-distance kernel; the boolean overlap mask is one byte.
BLOCK_BYTES_PER_ELEMENT = 3 * np.dtype(np.float64).itemsize + 1


@dataclass
class Workload:
    x: np.ndarray
    y: np.ndarray
    mask_x: np.ndarray
    mask_y: np.ndarray
    weights_a: np.ndarray
    weights_b: np.ndarray
    seed: int

    @property
    def n_a(self) -> int:
        return self.x.shape[0]

    @property
    def n_b(self) -> int:
        return self.y.shape[0]

    @property
    def d(self) -> int:
        return self.x.shape[1]


def make_workload(
    n_a: int = DEFAULT_N_A,
    n_b: int = DEFAULT_N_B,
    d: int = DEFAULT_D,
    missing_probability: float = DEFAULT_MISSING_PROBABILITY,
    seed: int = DEFAULT_SEED,
) -> Workload:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n_a, d))
    y = rng.normal(size=(n_b, d))
    mask_x = rng.random((n_a, d)) >= missing_probability
    mask_y = rng.random((n_b, d)) >= missing_probability
    # A few explicit tail/edge traps exercise missing entries at boundaries.
    mask_x[0, 0] = False
    mask_y[-1, -1] = False
    x[0, 0] = np.nan
    y[-1, -1] = np.nan
    weights_a = rng.random(n_a) + 0.2
    weights_b = rng.random(n_b) + 0.2
    return Workload(x, y, mask_x, mask_y, weights_a, weights_b, seed)


def normalized_weights(weights: np.ndarray) -> np.ndarray:
    return weights / weights.sum()


def run_full_pairwise(wl: Workload) -> dict[str, Any]:
    provider = MaskedFeatureCost(
        wl.x,
        wl.y,
        mask_x=wl.mask_x,
        mask_y=wl.mask_y,
        normalize_common=True,
    )
    cost_matrix = provider.block_cost(0, wl.n_a)
    a = normalized_weights(wl.weights_a)
    b = normalized_weights(wl.weights_b)
    reference = full_batch_transport(cost_matrix, a, b)
    return {
        "cost": reference.cost,
        "nnz": int(reference.plan.nnz),
        "cost_matrix_bytes": int(cost_matrix.nbytes),
        "method": reference.method,
    }


def run_sharded(wl: Workload, *, return_gradients: bool = False) -> dict[str, Any]:
    result = allocate_features(
        wl.x,
        wl.y,
        mask_x=wl.mask_x,
        mask_y=wl.mask_y,
        weights_a=wl.weights_a,
        weights_b=wl.weights_b,
        normalize_marginals=True,
        canonicalize=True,
        return_gradients=return_gradients,
        block_rows=SHARDED_BLOCK_ROWS,
        k_neighbors=32,
        max_rounds=30,
        add_budget=2048,
    )
    return {
        "cost": result.cost,
        "nnz": int(result.plan.nnz),
        "rounds": result.rounds,
        "candidate_edges": result.candidate_edges,
        "min_reduced_cost": result.min_reduced_cost,
        "converged": result.converged,
        "gradients": return_gradients,
    }


def time_repeated(fn: Callable[[], dict[str, Any]], iters: int, warmup: int) -> tuple[list[float], dict[str, Any]]:
    for _ in range(warmup):
        fn()
    samples: list[float] = []
    last: dict[str, Any] = {}
    for _ in range(iters):
        start = time.perf_counter()
        last = fn()
        samples.append(time.perf_counter() - start)
    return samples, last


def run_child(mode: str, args: argparse.Namespace) -> dict[str, Any]:
    wl = make_workload(args.n_a, args.n_b, args.d, seed=args.seed)
    dense_cost_bytes = wl.n_a * wl.n_b * np.dtype(np.float64).itemsize

    peak_traced: int | None = None
    if args.memory:
        tracemalloc.start(25)
        if mode == "baseline":
            last = run_full_pairwise(wl)
        elif mode == "sharded":
            last = run_sharded(wl, return_gradients=args.with_gradients)
        else:
            raise ValueError(f"unknown mode {mode}")
        _, peak_traced = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        samples_ms = [0.0]
    else:
        if mode == "baseline":
            samples, last = time_repeated(lambda: run_full_pairwise(wl), args.iters, args.warmup)
        elif mode == "sharded":
            samples, last = time_repeated(
                lambda: run_sharded(wl, return_gradients=args.with_gradients),
                args.iters,
                args.warmup,
            )
        else:
            raise ValueError(f"unknown mode {mode}")
        samples_ms = [value * 1000.0 for value in samples]

    rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if args.memory:
        pairs_per_second: float | None = None
        median_ms = 0.0
        min_ms = 0.0
        mean_ms = 0.0
    else:
        pairs_per_second = wl.n_a * wl.n_b / float(np.median(samples))
        median_ms = float(np.median(samples_ms))
        min_ms = float(min(samples_ms))
        mean_ms = float(np.mean(samples_ms))
    block_rows = min(SHARDED_BLOCK_ROWS, wl.n_a)
    streaming_block_bytes = block_rows * wl.n_b * BLOCK_BYTES_PER_ELEMENT
    return {
        "mode": mode,
        "n_a": wl.n_a,
        "n_b": wl.n_b,
        "d": wl.d,
        "iters": args.iters,
        "warmup": args.warmup,
        "samples_ms": samples_ms,
        "min_ms": min_ms,
        "median_ms": median_ms,
        "mean_ms": mean_ms,
        "pairs_per_second_median": pairs_per_second,
        "dense_cost_bytes": int(dense_cost_bytes),
        "streaming_block_bytes": int(streaming_block_bytes),
        "streaming_block_ratio_to_dense_cost": float(streaming_block_bytes / dense_cost_bytes),
        "tracemalloc_peak_bytes": None if peak_traced is None else int(peak_traced),
        "tracemalloc_peak_ratio_to_dense_cost": (
            None if peak_traced is None else float(peak_traced / dense_cost_bytes)
        ),
        "max_rss_kb": int(rss_kb),
        **last,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Batch OT allocator benchmark")
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--mode", choices=("baseline", "sharded"), default="sharded")
    parser.add_argument("--n-a", type=int, default=DEFAULT_N_A)
    parser.add_argument("--n-b", type=int, default=DEFAULT_N_B)
    parser.add_argument("--d", type=int, default=DEFAULT_D)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--iters", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--with-gradients", action="store_true")
    parser.add_argument("--memory", action="store_true", help="measure memory without timing repeats")
    parser.add_argument("--output", type=str, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = run_child(args.mode, args) if args.child else run_child(args.mode, args)
    text = json.dumps(report, indent=2, sort_keys=True)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            handle.write(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
