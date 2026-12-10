"""Sparse block gradient shards.

A sparse shard carries local coordinates inside explicitly identified blocks.
Scattering always uses the immutable global block intervals, so a zero or empty
block cannot shift the coordinates of a later block.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .layout import BlockLayout


@dataclass(frozen=True)
class SparseBlockShard:
    node_id: str
    block_ids: tuple[int, ...]
    local_indices: tuple[np.ndarray, ...]
    values: tuple[np.ndarray, ...]

    def __post_init__(self) -> None:
        if len(self.block_ids) != len(self.local_indices) or len(self.block_ids) != len(self.values):
            raise ValueError("block ids, indices, and values must have the same length")
        for indices, values in zip(self.local_indices, self.values):
            if indices.shape != values.shape or indices.ndim != 1:
                raise ValueError("each sparse block needs one-dimensional matching index/value arrays")
            if not np.issubdtype(indices.dtype, np.integer):
                raise ValueError("sparse indices must be integers")

    @classmethod
    def from_pairs(
        cls,
        node_id: str,
        pairs: Sequence[tuple[int, Sequence[int], Sequence[float]]],
    ) -> "SparseBlockShard":
        block_ids: list[int] = []
        indices: list[np.ndarray] = []
        values: list[np.ndarray] = []
        for block_id, local_index, local_value in pairs:
            index_array = np.asarray(local_index, dtype=np.int64)
            value_array = np.asarray(local_value, dtype=np.float64)
            block_ids.append(int(block_id))
            indices.append(index_array)
            values.append(value_array)
        return cls(node_id, tuple(block_ids), tuple(indices), tuple(values))

    def nnz(self) -> int:
        return int(sum(indices.size for indices in self.local_indices))


def scatter_sparse_shard(
    layout: BlockLayout,
    shard: SparseBlockShard,
    gradient: np.ndarray,
    *,
    check_ownership: bool = False,
) -> None:
    """Add one shard's sparse values into a dense global gradient vector."""
    layout.validate_partition()
    if gradient.shape != (layout.n_params,):
        raise ValueError("gradient shape must match layout.n_params")

    owned = set(layout.node_block_ids(shard.node_id)) if check_ownership else None
    for block_id, indices, values in zip(shard.block_ids, shard.local_indices, shard.values):
        start, end = layout.block_interval(block_id)
        block_size = end - start
        if indices.size and (indices.min() < 0 or indices.max() >= block_size):
            raise IndexError(
                f"sparse index outside block {block_id} interval [{start}, {end})"
            )
        if owned is not None and block_id not in owned:
            raise PermissionError(f"node {shard.node_id!r} does not own block {block_id}")
        if indices.size:
            gradient[start + indices] += values


def collect_sparse_shards(
    layout: BlockLayout,
    shards: Sequence[SparseBlockShard],
    *,
    check_ownership: bool = True,
) -> np.ndarray:
    gradient = np.zeros(layout.n_params, dtype=np.float64)
    for shard in shards:
        scatter_sparse_shard(layout, shard, gradient, check_ownership=check_ownership)
    return gradient


def dense_to_sparse_shards(
    layout: BlockLayout,
    gradient: np.ndarray,
    node_ids: Sequence[str] | None = None,
    *,
    include_zeros: bool = False,
) -> list[SparseBlockShard]:
    """Split a dense gradient into owner shards using exact nonzero coordinates."""
    if gradient.shape != (layout.n_params,):
        raise ValueError("gradient shape must match layout.n_params")
    node_ids = tuple(node_ids or layout.node_ids)
    by_node: dict[str, list[tuple[int, np.ndarray, np.ndarray]]] = {node: [] for node in node_ids}

    for block_id, owner in enumerate(layout.owners):
        start, end = layout.block_interval(block_id)
        block_gradient = gradient[start:end]
        indices = np.arange(block_gradient.size, dtype=np.int64)
        if not include_zeros:
            nonzero = np.flatnonzero(block_gradient != 0.0)
            indices = indices[nonzero]
            block_values = block_gradient[nonzero]
        else:
            block_values = block_gradient
        by_node[owner].append((block_id, indices, block_values))

    shards: list[SparseBlockShard] = []
    for node_id in node_ids:
        pairs = by_node[node_id]
        if pairs:
            shards.append(
                SparseBlockShard(
                    node_id=node_id,
                    block_ids=tuple(pair[0] for pair in pairs),
                    local_indices=tuple(pair[1] for pair in pairs),
                    values=tuple(pair[2] for pair in pairs),
                )
            )
    return shards
