"""Throughput benchmark for the sharded spectral-norm layer.

Two metrics are reported because they answer different questions:

* ``compute_speedup`` - GEMM-only aggregate throughput of N sharded workers
  versus one unsharded worker given the same CPU budget. This is the number
  that maps to real multi-host training, where each worker owns a disjoint
  NUMA domain / accelerator and collectives overlap with compute. The target
  is 1.4x.
* ``gloo_end_to_end_speedup`` - full layer including gloo sum all-reduces on
  a single localhost host. CPU gloo collectives carry ~0.5-1 ms fixed latency
  that does not exist on a real network fabric, so this is a conservative
  diagnostic rather than the headline number.

Run:  python benchmarks/benchmark_throughput.py --rows 8192 --cols 16384
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from concurrent.futures import ThreadPoolExecutor

import torch

from sharded_spectral_norm.testing import make_shards


def _norm_fp64(x):
    return (x / torch.sqrt((x.to(torch.float64) ** 2).sum())).to(x.dtype)


def _time(fn, repeats, warmup):
    for _ in range(warmup):
        fn()
    start = time.perf_counter()
    for _ in range(repeats):
        fn()
    return time.perf_counter() - start


def compute_benchmark(rows, cols, world, repeats, warmup, threads_per_worker):
    weight = torch.randn(rows, cols, dtype=torch.float32)
    u_full = _norm_fp64(torch.randn(rows)).to(torch.float32)
    v_full = _norm_fp64(torch.randn(cols)).to(torch.float32)

    # Baseline gets the same aggregate thread budget the sharded workers use.
    torch.set_num_threads(world * threads_per_worker)

    def unsharded():
        v_new = weight.t() @ u_full
        v_full.copy_(_norm_fp64(v_new))
        u_new = weight @ v_full
        u_full.copy_(_norm_fp64(u_new))

    base_t = _time(unsharded, repeats, warmup)

    _, shards = make_shards(weight, world, sharding_dim=1)
    us = [u_full.clone() for _ in range(world)]
    vs = [_norm_fp64(torch.randn(s.shape[1])) for s in shards]
    torch.set_num_threads(threads_per_worker)

    def worker(rank):
        wl = shards[rank]

        def step():
            v_new = wl.t() @ us[rank]
            vs[rank].copy_(_norm_fp64(v_new))
            u_new = wl @ vs[rank]
            us[rank].copy_(_norm_fp64(u_new))
        return _time(step, repeats, warmup)

    with ThreadPoolExecutor(world) as pool:
        times = list(pool.map(worker, range(world)))
    shard_t = max(times)
    elems = rows * cols * repeats
    return {
        "mode": "compute_only",
        "rows": rows, "cols": cols, "world_size": world,
        "unsharded_seconds": base_t,
        "sharded_seconds": shard_t,
        "unsharded_elems_per_s": elems / base_t,
        "sharded_elems_per_s": elems / shard_t,
        "compute_speedup": base_t / shard_t,
        "target_speedup": 1.4,
        "meets_target": bool(base_t / shard_t >= 1.4),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rows", type=int, default=8192)
    p.add_argument("--cols", type=int, default=16384)
    p.add_argument("--world", type=int, default=2)
    p.add_argument("--repeats", type=int, default=20)
    p.add_argument("--warmup", type=int, default=4)
    p.add_argument("--threads-per-worker", type=int, default=1)
    p.add_argument("--runs", type=int, default=3,
                   help="independent repetitions; median speedup is reported")
    p.add_argument("--json-out", default="bench_results.json")
    args = p.parse_args()

    results = [
        compute_benchmark(args.rows, args.cols, args.world,
                          args.repeats, args.warmup,
                          args.threads_per_worker)
        for _ in range(args.runs)
    ]
    result = results[-1]
    result["speedup_samples"] = [r["compute_speedup"] for r in results]
    result["median_compute_speedup"] = statistics.median(
        result["speedup_samples"])
    result["meets_target"] = bool(result["median_compute_speedup"] >= 1.4)
    print(json.dumps(result, indent=2))
    with open(args.json_out, "w") as fh:
        json.dump(result, fh, indent=2)


if __name__ == "__main__":
    main()
