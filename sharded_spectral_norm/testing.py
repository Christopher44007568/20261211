"""Helpers for exercising the sharded math inside one process."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Callable, TypeVar

import torch

from .backend import SimWorld, SimulatedBackend
from .sharding import ShardSpec, shard_tensor

T = TypeVar("T")


def run_replicated(
    world_size: int,
    fn: Callable[[int, SimulatedBackend], T],
    *,
    torch_threads: int = 1,
) -> list[T]:
    """Run ``fn(rank, backend)`` once per simulated worker, in parallel.

    One torch intra-op thread per worker keeps aggregate CPU usage bounded and
    mirrors one-process-per-worker deployments more closely.
    """
    torch.set_num_threads(torch_threads)
    world = SimWorld(world_size)
    errors: list[BaseException] = []

    def worker(rank: int) -> T:
        backend = SimulatedBackend(world, rank)
        return fn(rank, backend)

    with ThreadPoolExecutor(max_workers=world_size) as pool:
        futures = [pool.submit(worker, r) for r in range(world_size)]
        results = []
        for fut in futures:
            try:
                results.append(fut.result())
            except BaseException as exc:  # re-raised after draining
                errors.append(exc)
    if errors:
        raise errors[0]
    return results


def make_shards(weight: torch.Tensor, world_size: int,
                sharding_dim: int) -> tuple[list[ShardSpec], list[torch.Tensor]]:
    rows, cols = weight.shape
    specs, shards = [], []
    for rank in range(world_size):
        spec = ShardSpec(rows, cols, world_size, rank, sharding_dim)
        specs.append(spec)
        shards.append(shard_tensor(weight, spec))
    return specs, shards
