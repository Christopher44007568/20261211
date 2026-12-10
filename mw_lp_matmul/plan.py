"""Canonical contiguous shard plans for row-parallel matrix multiplication.

A shard plan is a pure function of ``(dimension, worker_count)``.  The same
plan is used by every backend, so worker completion order never changes the
global row mapping.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence


@dataclass(frozen=True)
class Shard:
    """A contiguous half-open row range ``[start, end)``."""

    shard_id: int
    start: int
    end: int

    @property
    def size(self) -> int:
        return self.end - self.start


@dataclass(frozen=True)
class ShardPlan:
    dimension: int
    worker_count: int
    shards: tuple[Shard, ...]

    @property
    def ranges(self) -> tuple[tuple[int, int], ...]:
        return tuple((shard.start, shard.end) for shard in self.shards)

    def shard_by_id(self, shard_id: int) -> Shard:
        return self.shards[shard_id]

    def execution_order(self, order: Sequence[int] | None = None) -> tuple[Shard, ...]:
        """Return shards in the requested execution order.

        The returned objects still carry their canonical ``shard_id`` and
        global range.  Callers write each result into its canonical slice.
        """
        if order is None:
            return self.shards
        validate_order(order, self.worker_count)
        return tuple(self.shards[shard_id] for shard_id in order)


def contiguous_plan(dimension: int, worker_count: int) -> ShardPlan:
    """Split ``dimension`` into ``worker_count`` balanced contiguous pieces.

    The remainder is assigned to the first shards.  When ``worker_count`` is
    larger than ``dimension``, trailing shards are explicitly empty rather
    than omitted.  This makes empty batches and more workers than rows part
    of the normal contract.
    """
    if isinstance(dimension, bool) or not isinstance(dimension, int):
        raise TypeError("dimension must be an integer")
    if isinstance(worker_count, bool) or not isinstance(worker_count, int):
        raise TypeError("worker_count must be an integer")
    if dimension < 0:
        raise ValueError("dimension must be non-negative")
    if worker_count < 1:
        raise ValueError("worker_count must be at least 1")

    base_size, remainder = divmod(dimension, worker_count)
    shards: list[Shard] = []
    cursor = 0
    for shard_id in range(worker_count):
        size = base_size + (1 if shard_id < remainder else 0)
        start = cursor
        end = cursor + size
        shards.append(Shard(shard_id=shard_id, start=start, end=end))
        cursor = end

    if cursor != dimension:
        raise RuntimeError("internal shard partition did not cover the dimension")
    return ShardPlan(dimension=dimension, worker_count=worker_count, shards=tuple(shards))


def validate_order(order: Iterable[int], worker_count: int) -> tuple[int, ...]:
    """Validate a permutation of canonical shard ids."""
    values = tuple(int(value) for value in order)
    expected = tuple(range(worker_count))
    if tuple(sorted(values)) != expected or len(set(values)) != len(values):
        raise ValueError(
            f"shard order must be a permutation of {expected}, got {values!r}"
        )
    return values
