"""Sharding metadata and partition helpers for a 2-D matrix.

Two sharding semantics are supported:

* ``sharding_dim == 1`` (column / feature sharding): every worker owns
  ``W[:, local_cols]``. The left singular vector ``u`` is replicated and the
  right singular vector ``v`` is sharded identically to the columns.
* ``sharding_dim == 0`` (row / output sharding): every worker owns
  ``W[local_rows, :]``. The right singular vector ``v`` is replicated and the
  left singular vector ``u`` is sharded identically to the rows.

Uneven partitions are supported explicitly through explicit boundary lists,
so ``dim_size`` does not need to be divisible by ``world_size``.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch


def _boundaries(dim_size: int, world_size: int) -> list[tuple[int, int]]:
    base, rem = divmod(dim_size, world_size)
    spans: list[int] = [base + (1 if r < rem else 0) for r in range(world_size)]
    bounds: list[tuple[int, int]] = []
    start = 0
    for span in spans:
        bounds.append((start, start + span))
        start += span
    return bounds


@dataclass(frozen=True)
class ShardSpec:
    """Topology metadata for one logical 2-D weight matrix."""

    rows: int
    cols: int
    world_size: int
    rank: int
    sharding_dim: int = 1

    def __post_init__(self) -> None:
        if self.sharding_dim not in (0, 1):
            raise ValueError(f"sharding_dim must be 0 or 1, got {self.sharding_dim}")
        if not (0 <= self.rank < self.world_size):
            raise ValueError("rank outside [0, world_size)")
        if self.rows <= 0 or self.cols <= 0 or self.world_size <= 0:
            raise ValueError("rows, cols and world_size must be positive")

    @property
    def bounds(self) -> list[tuple[int, int]]:
        dim_size = self.cols if self.sharding_dim == 1 else self.rows
        return _boundaries(dim_size, self.world_size)

    @property
    def local_start(self) -> int:
        return self.bounds[self.rank][0]

    @property
    def local_size(self) -> int:
        start, end = self.bounds[self.rank]
        return end - start

    @property
    def local_shape(self) -> tuple[int, int]:
        if self.sharding_dim == 1:
            return (self.rows, self.local_size)
        return (self.local_size, self.cols)

    def identity(self) -> dict:
        """Stable topology fingerprint embedded in checkpoints."""
        return {
            "rows": self.rows,
            "cols": self.cols,
            "world_size": self.world_size,
            "sharding_dim": self.sharding_dim,
            "bounds": [list(b) for b in self.bounds],
        }


def shard_tensor(weight: torch.Tensor, spec: ShardSpec) -> torch.Tensor:
    """Extract this rank's shard from a fully materialized 2-D tensor."""
    if tuple(weight.shape) != (spec.rows, spec.cols):
        raise ValueError(
            f"weight shape {tuple(weight.shape)} != spec {(spec.rows, spec.cols)}"
        )
    start, end = spec.bounds[spec.rank]
    if spec.sharding_dim == 1:
        return weight[:, start:end].contiguous()
    return weight[start:end, :].contiguous()


def gather_shards(
    local_shards: list[torch.Tensor], spec: ShardSpec
) -> torch.Tensor:
    """Inverse of :func:`shard_tensor` using every rank's shard (single-process)."""
    if len(local_shards) != spec.world_size:
        raise ValueError("need exactly one shard per rank")
    out = local_shards[0].new_empty((spec.rows, spec.cols))
    if spec.sharding_dim == 1:
        for r, (start, end) in enumerate(spec.bounds):
            out[:, start:end] = local_shards[r]
        return out
    for r, (start, end) in enumerate(spec.bounds):
        out[start:end, :] = local_shards[r]
    return out
