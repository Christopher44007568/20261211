"""Collective-communication backends.

The numerical code only depends on the small :class:`CollectiveBackend`
interface, so the exact same implementation runs against real process groups
(:class:`DistBackend`, gloo/nccl) or an in-process threaded simulator
(:class:`SimulatedBackend` + :class:`SimWorld`).
"""
from __future__ import annotations

import threading

import torch


class CollectiveBackend:
    """Minimal all-reduce / topology contract used by the SN math."""

    @property
    def rank(self) -> int:
        raise NotImplementedError

    @property
    def world_size(self) -> int:
        raise NotImplementedError

    def all_reduce_sum_(self, tensor: torch.Tensor) -> torch.Tensor:
        """In-place sum reduction over all workers; result is replicated."""
        raise NotImplementedError

    def all_reduce_sum_batched_(
        self, tensors: list[torch.Tensor]
    ) -> list[torch.Tensor]:
        """Fused variant: reduce several tensors with a single collective.

        Default implementation falls back to sequential reductions; backends
        override this where one large all-reduce is cheaper than many small
        ones (the common gloo latency-bound regime on CPU).
        """
        for tensor in tensors:
            self.all_reduce_sum_(tensor)
        return tensors


class DistBackend(CollectiveBackend):
    """Backend backed by a live ``torch.distributed`` process group."""

    def __init__(self, group: "object | None" = None) -> None:
        import torch.distributed as dist

        if not dist.is_available() or not dist.is_initialized():
            raise RuntimeError("torch.distributed must be initialized for DistBackend")
        self._dist = dist
        self._group = group

    @property
    def rank(self) -> int:
        return self._dist.get_rank(self._group)

    @property
    def world_size(self) -> int:
        return self._dist.get_world_size(self._group)

    def all_reduce_sum_(self, tensor: torch.Tensor) -> torch.Tensor:
        self._dist.all_reduce(tensor, op=self._dist.ReduceOp.SUM, group=self._group)
        return tensor

    def all_reduce_sum_batched_(self, tensors):
        if not tensors:
            return tensors
        flat = torch.cat([t.reshape(-1) for t in tensors])
        self._dist.all_reduce(flat, op=self._dist.ReduceOp.SUM,
                              group=self._group)
        offset = 0
        for tensor in tensors:
            numel = tensor.numel()
            tensor.copy_(flat[offset:offset + numel].view_as(tensor))
            offset += numel
        return tensors


class SimWorld:
    """Shared state for the threaded single-process simulator."""

    def __init__(self, world_size: int) -> None:
        if world_size < 1:
            raise ValueError("world_size must be >= 1")
        self.world_size = world_size
        self._barrier_a = threading.Barrier(world_size)
        self._barrier_b = threading.Barrier(world_size)
        self._lock = threading.Lock()
        self._slots: dict[int, dict[int, torch.Tensor]] = {}
        self._epoch = 0
        self._local = threading.local()

    def _set_rank(self, rank: int) -> None:
        self._local.rank = rank

    def _all_reduce_sum_(self, tensor: torch.Tensor) -> torch.Tensor:
        rank = self._local.rank
        self._barrier_a.wait()
        with self._lock:
            slot_id = self._epoch
            self._slots.setdefault(slot_id, {})[rank] = tensor.detach().clone()
        self._barrier_b.wait()
        with self._lock:
            parts = self._slots[slot_id]
            total = torch.stack([parts[r] for r in range(self.world_size)]).sum(dim=0)
        tensor.copy_(total)
        self._barrier_a.wait()
        with self._lock:
            if rank == 0:
                del self._slots[slot_id]
                self._epoch += 1
        self._barrier_b.wait()
        return tensor

    def _all_reduce_batched_(self, tensors):
        rank = self._local.rank
        self._barrier_a.wait()
        with self._lock:
            slot_id = self._epoch
            self._slots.setdefault(slot_id, {})[rank] = [
                t.detach().clone() for t in tensors]
        self._barrier_b.wait()
        with self._lock:
            parts = self._slots[slot_id]
            totals = [
                torch.stack([parts[r][i] for r in range(self.world_size)]
                            ).sum(dim=0)
                for i in range(len(tensors))]
        for tensor, total in zip(tensors, totals):
            tensor.copy_(total)
        self._barrier_a.wait()
        with self._lock:
            if rank == 0:
                del self._slots[slot_id]
                self._epoch += 1
        self._barrier_b.wait()
        return tensors


class SimulatedBackend(CollectiveBackend):
    """Thread-local backend participating in one :class:`SimWorld`."""

    def __init__(self, world: SimWorld, rank: int) -> None:
        if not (0 <= rank < world.world_size):
            raise ValueError("rank outside world")
        self._world = world
        world._set_rank(rank)
        self._rank = rank

    @property
    def rank(self) -> int:
        return self._rank

    @property
    def world_size(self) -> int:
        return self._world.world_size

    def all_reduce_sum_(self, tensor: torch.Tensor) -> torch.Tensor:
        return self._world._all_reduce_sum_(tensor)

    def all_reduce_sum_batched_(self, tensors):
        return self._world._all_reduce_batched_(tensors)
