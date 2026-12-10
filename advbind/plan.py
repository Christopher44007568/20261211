"""Deterministic re-sharding plans keyed by canonical sample identity."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from .identity import splitmix64_array


@dataclass(frozen=True)
class Shard:
    rank: int
    sample_ids: np.ndarray

    @property
    def size(self) -> int:
        return int(self.sample_ids.shape[0])


@dataclass(frozen=True)
class ShardPlan:
    step: int
    worker_count: int
    seed: int
    permutation: np.ndarray
    shards: tuple[Shard, ...]
    plan_id: str

    def owner_map(self) -> np.ndarray:
        owner = np.empty(self.permutation.shape[0], dtype=np.int64)
        for shard in self.shards:
            owner[shard.sample_ids] = shard.rank
        return owner

    def shard_for_rank(self, rank: int) -> Shard:
        return self.shards[rank]

    def to_dict(self) -> dict:
        return {
            "step": self.step,
            "worker_count": self.worker_count,
            "seed": self.seed,
            "plan_id": self.plan_id,
            "permutation": [int(x) for x in self.permutation],
            "shards": [
                {"rank": shard.rank, "sample_ids": [int(x) for x in shard.sample_ids]}
                for shard in self.shards
            ],
        }


def deterministic_permutation(sample_count: int, seed: int, step: int) -> np.ndarray:
    """Create a topology-independent permutation for one training step."""
    if sample_count < 0:
        raise ValueError("sample_count must be non-negative")
    domain_seed = (int(seed) ^ (int(step) * 0x9E3779B97F4A7C15)) & 0xFFFFFFFFFFFFFFFF
    inputs = np.arange(sample_count, dtype=np.uint64) + np.uint64(domain_seed)
    keys = splitmix64_array(inputs)
    return np.argsort(keys, kind="stable").astype(np.int64, copy=False)


def make_shard_plan(
    sample_count: int,
    worker_count: int,
    step: int,
    seed: int,
) -> ShardPlan:
    """Split the same deterministic permutation into ``worker_count`` shards.

    The permutation does not depend on worker count.  Changing W therefore
    changes only boundaries, never the canonical order or sample identity.
    """
    if worker_count < 1:
        raise ValueError("worker_count must be at least 1")

    permutation = deterministic_permutation(sample_count, seed, step)
    base_size, remainder = divmod(sample_count, worker_count)
    sizes = [base_size + (1 if rank < remainder else 0) for rank in range(worker_count)]
    edges = np.cumsum([0, *sizes], dtype=np.int64)

    shards = tuple(
        Shard(rank=rank, sample_ids=permutation[int(edges[rank]):int(edges[rank + 1])].copy())
        for rank in range(worker_count)
    )

    plan_bytes = b"|".join(
        [
            str(seed).encode(),
            str(step).encode(),
            str(worker_count).encode(),
            permutation.tobytes(),
        ]
    )
    plan_id = hashlib.sha256(plan_bytes).hexdigest()[:16]
    return ShardPlan(
        step=int(step),
        worker_count=int(worker_count),
        seed=int(seed),
        permutation=permutation,
        shards=shards,
        plan_id=plan_id,
    )


def validate_partition(plan: ShardPlan, sample_count: int) -> None:
    ids = np.concatenate([shard.sample_ids for shard in plan.shards]) if plan.shards else np.array([], dtype=np.int64)
    if ids.shape != (sample_count,):
        raise RuntimeError(f"shard partition has {ids.shape[0]} ids, expected {sample_count}")
    if np.any(np.sort(ids) != np.arange(sample_count, dtype=np.int64)):
        raise RuntimeError("shard partition does not contain every sample exactly once")
