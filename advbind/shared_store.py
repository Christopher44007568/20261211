"""Named shared-memory tables for identity-indexed binding on one node."""

from __future__ import annotations

from multiprocessing.shared_memory import SharedMemory
from typing import Sequence

import torch
import torch.distributed as dist


class SharedBindingStore:
    """Shared canonical tables indexed by global sample id and worker rank."""

    def __init__(
        self,
        rank: int,
        world: int,
        sample_count: int,
        input_dim: int,
        gradient_elements: int = 0,
    ) -> None:
        self.rank = int(rank)
        self.world = int(world)
        self.sample_count = int(sample_count)
        self.input_dim = int(input_dim)
        self.gradient_elements = int(gradient_elements)

        self._segments: list[SharedMemory] = []
        self._owned_names: list[str] = []

        if self.rank == 0:
            self.delta_shm = self._create_segment(self.sample_count * self.input_dim * 8)
            self.clean_shm = self._create_segment(self.sample_count * 8)
            self.training_shm = self._create_segment(self.sample_count * 8)
            self.rss_shm = self._create_segment(self.world * 8)
            self.gradient_shm = (
                self._create_segment(self.world * self.gradient_elements * 8)
                if self.gradient_elements > 0
                else None
            )
            names = [
                self.delta_shm.name,
                self.clean_shm.name,
                self.training_shm.name,
                self.rss_shm.name,
                self.gradient_shm.name if self.gradient_shm is not None else "",
            ]
        else:
            self.delta_shm = self.clean_shm = self.training_shm = self.rss_shm = None
            self.gradient_shm = None
            names = [None, None, None, None]

        if dist.is_available() and dist.is_initialized():
            broadcast_names: list[list[str | None]] = [names]
            dist.broadcast_object_list(broadcast_names, src=0)
            names = broadcast_names[0]

        if self.rank != 0:
            self.delta_shm = SharedMemory(name=names[0])
            self.clean_shm = SharedMemory(name=names[1])
            self.training_shm = SharedMemory(name=names[2])
            self.rss_shm = SharedMemory(name=names[3])
            self.gradient_shm = SharedMemory(name=names[4]) if names[4] else None
            self._segments = [
                self.delta_shm,
                self.clean_shm,
                self.training_shm,
                self.rss_shm,
                *( [self.gradient_shm] if self.gradient_shm is not None else [] ),
            ]

        self.delta = torch.frombuffer(self.delta_shm.buf, dtype=torch.float64).view(
            self.sample_count,
            self.input_dim,
        )
        self.clean_losses = torch.frombuffer(self.clean_shm.buf, dtype=torch.float64).view(
            self.sample_count
        )
        self.training_losses = torch.frombuffer(self.training_shm.buf, dtype=torch.float64).view(
            self.sample_count
        )
        self.worker_rss_kib = torch.frombuffer(self.rss_shm.buf, dtype=torch.int64).view(
            self.world
        )
        if self.gradient_shm is not None:
            self.gradient_rows = torch.frombuffer(
                self.gradient_shm.buf,
                dtype=torch.float64,
            ).view(self.world, self.gradient_elements)
        else:
            self.gradient_rows = None

    def _create_segment(self, size: int) -> SharedMemory:
        segment = SharedMemory(create=True, size=max(1, int(size)))
        self._segments.append(segment)
        self._owned_names.append(segment.name)
        return segment

    def close(self) -> None:
        for segment in self._segments:
            try:
                segment.close()
            except FileNotFoundError:
                pass

    def unlink(self) -> None:
        for name in self._owned_names:
            try:
                SharedMemory(name=name).unlink()
            except FileNotFoundError:
                pass

    def initialize_delta(self, delta: torch.Tensor) -> None:
        if self.rank == 0:
            self.delta.copy_(delta.to(dtype=torch.float64))
        if dist.is_available() and dist.is_initialized():
            dist.barrier()
