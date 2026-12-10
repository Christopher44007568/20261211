"""Fixed block and node-shard layout.

The layout is immutable for a delivered trajectory.  Node failure recovery
may replace a runtime node, but it never changes ``block_sizes`` or the global
parameter intervals.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np


NODE_IDS = tuple(f"node-{index}" for index in range(8))


@dataclass(frozen=True)
class BlockLayout:
    n_params: int
    block_size: int = 2
    node_count: int = 4
    assignment: str = "contiguous"
    node_ids: tuple[str, ...] | None = None
    owner_override: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if self.node_ids is None:
            object.__setattr__(
                self, "node_ids", tuple(f"node-{index}" for index in range(self.node_count))
            )
        if self.n_params < 0:
            raise ValueError("n_params must be non-negative")
        if self.block_size <= 0:
            raise ValueError("block_size must be positive")
        if self.node_count <= 0:
            raise ValueError("node_count must be positive")
        if self.assignment not in {"contiguous", "round_robin", "custom"}:
            raise ValueError("assignment must be contiguous, round_robin, or custom")
        if len(self.node_ids) != self.node_count:
            raise ValueError("node_ids length must equal node_count")
        if len(set(self.node_ids)) != self.node_count:
            raise ValueError("node ids must be unique")
        if self.owner_override is not None and len(self.owner_override) != self.num_blocks:
            raise ValueError("owner_override length must equal num_blocks")

    @property
    def num_blocks(self) -> int:
        if self.n_params == 0:
            return 0
        return (self.n_params + self.block_size - 1) // self.block_size

    @property
    def block_sizes(self) -> tuple[int, ...]:
        if self.num_blocks == 0:
            return ()
        full, tail = divmod(self.n_params, self.block_size)
        sizes = [self.block_size] * full
        if tail:
            sizes.append(tail)
        return tuple(sizes)

    @property
    def starts(self) -> tuple[int, ...]:
        starts: list[int] = []
        offset = 0
        for size in self.block_sizes:
            starts.append(offset)
            offset += size
        return tuple(starts)

    @property
    def ends(self) -> tuple[int, ...]:
        return tuple(start + size for start, size in zip(self.starts, self.block_sizes))

    @property
    def owners(self) -> tuple[str, ...]:
        if self.owner_override is not None:
            return self.owner_override

        count = self.num_blocks
        if count == 0:
            return ()

        if self.assignment == "round_robin":
            return tuple(self.node_ids[block % self.node_count] for block in range(count))

        boundaries = []
        used = 0
        base, remainder = divmod(count, self.node_count)
        for node_index in range(self.node_count):
            used += base + (1 if node_index < remainder else 0)
            boundaries.append(used)

        owners: list[str] = []
        for block in range(count):
            node_index = int(np.searchsorted(boundaries, block + 1, side="left"))
            node_index = min(node_index, self.node_count - 1)
            owners.append(self.node_ids[node_index])
        return tuple(owners)

    def block_interval(self, block_id: int) -> tuple[int, int]:
        if not 0 <= block_id < self.num_blocks:
            raise IndexError(f"block {block_id} is outside [0, {self.num_blocks})")
        return self.starts[block_id], self.ends[block_id]

    def block_slice(self, block_id: int) -> slice:
        start, end = self.block_interval(block_id)
        return slice(start, end)

    def node_block_ids(self, node_id: str) -> tuple[int, ...]:
        if node_id not in self.node_ids:
            raise KeyError(f"unknown node {node_id!r}")
        return tuple(block for block, owner in enumerate(self.owners) if owner == node_id)

    def node_interval(self, node_id: str) -> tuple[int, int] | None:
        """Return the contiguous global-coordinate interval for contiguous assignment."""
        blocks = self.node_block_ids(node_id)
        if not blocks:
            return None
        if blocks != tuple(range(blocks[0], blocks[-1] + 1)):
            return None
        return self.starts[blocks[0]], self.ends[blocks[-1]]

    def validate_partition(self) -> None:
        if self.ends and self.ends[-1] != self.n_params:
            raise ValueError("block intervals do not cover all parameters")
        for previous_end, next_start in zip(self.ends[:-1], self.starts[1:]):
            if previous_end != next_start:
                raise ValueError("block intervals overlap or have a gap")
        for owner in self.owners:
            if owner not in self.node_ids:
                raise ValueError("block owner is not a registered node")

    def fingerprint(self) -> str:
        import hashlib

        payload = repr(
            (
                self.n_params,
                self.block_size,
                self.node_count,
                self.assignment,
                self.node_ids,
                self.block_sizes,
                self.starts,
                self.owners,
            )
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()[:16]

    def to_dict(self) -> dict:
        return {
            "n_params": self.n_params,
            "block_size": self.block_size,
            "node_count": self.node_count,
            "assignment": self.assignment,
            "node_ids": list(self.node_ids),
            "owner_override": list(self.owner_override) if self.owner_override else None,
            "block_sizes": list(self.block_sizes),
            "starts": list(self.starts),
            "owners": list(self.owners),
            "fingerprint": self.fingerprint(),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "BlockLayout":
        owner_override = data.get("owner_override")
        return cls(
            n_params=int(data["n_params"]),
            block_size=int(data.get("block_size", 2)),
            node_count=int(data.get("node_count", len(data.get("node_ids", [])) or 1)),
            assignment=str(data.get("assignment", "contiguous")),
            node_ids=tuple(data.get("node_ids", NODE_IDS[: int(data.get("node_count", 4))])),
            owner_override=tuple(owner_override) if owner_override else None,
        )


def contiguous_layout(n_params: int, node_count: int = 4, block_size: int = 2) -> BlockLayout:
    return BlockLayout(
        n_params=n_params,
        block_size=block_size,
        node_count=node_count,
        assignment="contiguous",
        node_ids=tuple(f"node-{index}" for index in range(node_count)),
    )
