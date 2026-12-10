"""Benchmark dense activation processing against the sparse token path.

The workload is a shape-preserving feed-forward block applied to a batch of
token activations. The dense path processes every token. The sparse path
deterministically selects a token subset, runs the same block on a compact
batch and scatters results back to original indices.

Reported metrics
----------------
* ``speedup``: dense median time / sparse median time.
* ``work_ratio``: selected tokens / all tokens, i.e. the fraction of expensive
  block work performed by the sparse path. Selection and scatter are measured
  as part of the sparse time but do not change the work ratio definition.
"""

from __future__ import annotations

import argparse
import json
import sys
import statistics
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sparsification import sparse_apply_tokens, sparse_work_ratio


class FeedForward(nn.Module):
    def __init__(self, features: int, hidden: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(features, hidden),
            nn.GELU(),
            nn.Linear(hidden, features),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@dataclass
class BenchmarkResult:
    tokens: int
    features: int
    hidden: int
    k: int
    work_ratio: float
    dense_ms: float
    sparse_ms: float
    selection_scatter_ms: float
    speedup: float
    repeats: int
    warmup: int
    threads: int


def _median_ms(fn, repeats: int, warmup: int) -> float:
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - start) * 1000.0)
    return statistics.median(samples)


def run_benchmark(
    tokens: int,
    features: int,
    hidden: int,
    k: int,
    repeats: int,
    warmup: int,
    threads: int,
) -> BenchmarkResult:
    torch.set_num_threads(threads)
    torch.manual_seed(20261211)
    block = FeedForward(features, hidden)
    x = torch.randn(tokens, features)
    scores = torch.randn(tokens)

    dense = lambda: block(x)
    sparse = lambda: sparse_apply_tokens(x, scores, k, block)

    # Isolate selection/gather/scatter overhead with an identity body.
    overhead = lambda: sparse_apply_tokens(x, scores, k, nn.Identity())

    dense_ms = _median_ms(dense, repeats, warmup)
    sparse_ms = _median_ms(sparse, repeats, warmup)
    overhead_ms = _median_ms(overhead, repeats, warmup)

    return BenchmarkResult(
        tokens=tokens,
        features=features,
        hidden=hidden,
        k=k,
        work_ratio=sparse_work_ratio(tokens, k),
        dense_ms=round(dense_ms, 4),
        sparse_ms=round(sparse_ms, 4),
        selection_scatter_ms=round(overhead_ms, 4),
        speedup=round(dense_ms / sparse_ms, 3),
        repeats=repeats,
        warmup=warmup,
        threads=threads,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, default=4096)
    parser.add_argument("--features", type=int, default=1024)
    parser.add_argument("--hidden", type=int, default=4096)
    parser.add_argument("--k", type=int, default=1638)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()

    result = run_benchmark(
        tokens=args.tokens,
        features=args.features,
        hidden=args.hidden,
        k=args.k,
        repeats=args.repeats,
        warmup=args.warmup,
        threads=args.threads,
    )
    print(json.dumps(asdict(result), indent=2))


if __name__ == "__main__":
    main()
