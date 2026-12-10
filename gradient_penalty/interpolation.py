"""Canonical random interpolation points and identity-preserving shards."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import torch

DEFAULT_SEED = 20261211


def canonical_alpha(
    batch_size: int,
    seed: Optional[int],
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Generate one deterministic coefficient per global sample index.

    The generator is seeded from the run seed only.  Worker count, shard
    order and completion order never consume a shared RNG stream.  Shards
    index this canonical vector by their global sample ids.
    """

    if batch_size < 0:
        raise ValueError("batch_size must be non-negative")
    device = torch.device(device)
    if batch_size == 0:
        return torch.empty((0,), dtype=dtype, device=device)

    generator = torch.Generator(device=device)
    if seed is not None:
        generator.manual_seed(int(seed) & 0xFFFFFFFFFFFFFFFF)
    return torch.rand(
        batch_size,
        dtype=dtype,
        device=device,
        generator=generator,
    )


@dataclass(frozen=True)
class InterpolationPlan:
    """Canonical interpolation coefficients for a complete batch."""

    batch_size: int
    seed: Optional[int] = DEFAULT_SEED
    alpha: Optional[torch.Tensor] = None
    dtype: torch.dtype = torch.float64
    device: torch.device | str = "cpu"

    def __post_init__(self) -> None:
        if self.batch_size < 0:
            raise ValueError("batch_size must be non-negative")
        if self.alpha is None:
            object.__setattr__(
                self,
                "alpha",
                canonical_alpha(self.batch_size, self.seed, self.dtype, self.device),
            )

    def broadcast_shape(self, ndim: int) -> torch.Size:
        return torch.Size((self.batch_size, *([1] * (ndim - 1))))


def make_interpolation(
    real: torch.Tensor,
    fake: torch.Tensor,
    alpha: torch.Tensor,
) -> torch.Tensor:
    """Build detached leaf interpolation points.

    Detaching before enabling gradients preserves non-contiguous strides and
    makes the interpolation point, rather than the generator inputs, the
    differentiation target.
    """

    if real.shape[0] != fake.shape[0]:
        raise ValueError(
            f"real and fake batch sizes differ: {real.shape[0]} vs {fake.shape[0]}"
        )
    batch_size = real.shape[0]
    alpha_flat = alpha.reshape(batch_size)
    broadcast = alpha_flat.view(batch_size, *([1] * (real.ndim - 1)))
    interpolated = (
        broadcast * real.to(dtype=alpha.dtype)
        + (1.0 - broadcast) * fake.to(dtype=alpha.dtype)
    )
    return interpolated.detach()


@dataclass(frozen=True)
class Shard:
    """A worker's disjoint set of global sample indices."""

    rank: int
    indices: torch.Tensor
    mode: str

    @property
    def size(self) -> int:
        return int(self.indices.numel())


def make_shards(
    batch_size: int,
    workers: int,
    mode: str = "contiguous",
) -> list[Shard]:
    """Partition global sample ids without omitting the final tail.

    ``contiguous`` uses balanced ranges.  ``strided`` assigns ids
    ``rank, rank + workers, ...``.  Both partitions are disjoint and cover
    every id from zero through ``batch_size - 1``.
    """

    if batch_size < 0:
        raise ValueError("batch_size must be non-negative")
    if workers < 1:
        raise ValueError("workers must be at least one")
    if batch_size == 0:
        return []
    if mode not in ("contiguous", "strided"):
        raise ValueError(f"unknown sharding mode: {mode!r}")

    worker_count = min(int(workers), batch_size)
    shards: list[Shard] = []

    if mode == "contiguous":
        base_size, remainder = divmod(batch_size, worker_count)
        start = 0
        for rank in range(worker_count):
            size = base_size + (1 if rank < remainder else 0)
            indices = torch.arange(start, start + size, dtype=torch.long)
            shards.append(Shard(rank=rank, indices=indices, mode=mode))
            start += size
        return shards

    for rank in range(worker_count):
        indices = torch.arange(rank, batch_size, worker_count, dtype=torch.long)
        shards.append(Shard(rank=rank, indices=indices, mode=mode))
    return shards


def validate_partition(
    shards: Sequence[Shard],
    batch_size: int,
) -> None:
    """Raise if shards overlap or omit any global sample."""

    if batch_size == 0:
        if shards:
            raise ValueError("empty batch cannot contain non-empty shards")
        return
    ids = torch.cat([shard.indices.reshape(-1) for shard in shards], dim=0)
    if ids.numel() != batch_size or torch.unique(ids).numel() != batch_size:
        raise ValueError("worker shards do not form a disjoint complete partition")
    if int(ids.min()) != 0 or int(ids.max()) != batch_size - 1:
        raise ValueError("worker shard ids are outside the batch range")
