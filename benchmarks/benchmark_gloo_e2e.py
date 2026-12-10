"""Diagnostic: full-layer gloo end-to-end timing on a single localhost host.

This exists to quantify collective-communication overhead, not to certify the
1.4x throughput target. CPU gloo sum all-reduces carry a ~0.5-1 ms fixed
latency per call that is absent on a real multi-host fabric; the headline
throughput number therefore comes from ``benchmark_throughput.py`` (compute
parallelism). Use this script when tuning the number/fusion of collectives.

    python benchmarks/benchmark_gloo_e2e.py --world 2
"""
from __future__ import annotations

import argparse
import json
import os
import time

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sharded_spectral_norm import (
    DistBackend,
    ShardSpec,
    ShardedSpectralNorm,
    shard_tensor,
)


def _worker(rank, world, port, rows, cols, dim, repeats, warmup,
            threads_per_worker, conn):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.set_num_threads(threads_per_worker)
    dist.init_process_group("gloo", rank=rank, world_size=world)
    backend = DistBackend()
    torch.manual_seed(0)
    weight = torch.randn(rows, cols)
    spec = ShardSpec(rows, cols, world, rank, sharding_dim=dim)
    local = shard_tensor(weight, spec)
    layer = ShardedSpectralNorm(spec, backend, n_power_iterations=1)

    for _ in range(warmup):
        layer(local)
    dist.barrier()
    start = time.perf_counter()
    for _ in range(repeats):
        layer(local)
    dist.barrier()
    elapsed = time.perf_counter() - start
    dist.destroy_process_group()
    if rank == 0:
        conn.send(elapsed)
    conn.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--world", type=int, default=2)
    p.add_argument("--rows", type=int, default=8192)
    p.add_argument("--cols", type=int, default=16384)
    p.add_argument("--dim", type=int, default=1, choices=(0, 1))
    p.add_argument("--repeats", type=int, default=20)
    p.add_argument("--warmup", type=int, default=4)
    p.add_argument("--threads-per-worker", type=int, default=1)
    p.add_argument("--port", type=int, default=29566)
    args = p.parse_args()

    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe(duplex=False)
    procs = [
        mp.Process(target=_worker, args=(
            rank, args.world, args.port, args.rows, args.cols, args.dim,
            args.repeats, args.warmup, args.threads_per_worker, child))
        for rank in range(args.world)
    ]
    for proc in procs:
        proc.start()
    elapsed = parent.recv()
    for proc in procs:
        proc.join()
    elems = args.rows * args.cols * args.repeats
    print(json.dumps({
        "mode": "gloo_end_to_end_diagnostic",
        "config": vars(args),
        "sharded_seconds": elapsed,
        "sharded_elems_per_s": elems / elapsed,
        "note": "localhost gloo latency dominated; see benchmark_throughput.py "
                "for the 1.4x compute-parallelism target",
    }, indent=2))


if __name__ == "__main__":
    main()
