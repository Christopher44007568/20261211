"""In-process shard runtime with explicit barriers and journal recovery."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

from ._native import block_update_2x2 as native_block_update, kernel_available
from .layout import BlockLayout
from .matrix import BlockPreconditioner


class ShardRuntimeError(RuntimeError):
    pass


class NodeMissingError(ShardRuntimeError):
    pass


class ShardRecoveryError(ShardRuntimeError):
    pass


@dataclass
class NodeState:
    node_id: str
    block_ids: tuple[int, ...]
    shard_packed: Optional[np.ndarray] = None
    active: bool = True
    last_step: int = -1
    block_interval: Optional[tuple[int, int]] = None


@dataclass
class RecoveryEvent:
    step: int
    node_id: str
    reason: str
    checksum: str

    def to_dict(self) -> dict:
        return {
            "step": self.step,
            "node_id": self.node_id,
            "reason": self.reason,
            "checksum": self.checksum,
        }


class ShardRuntime:
    """Logical node shards over one immutable block layout.

    The runtime is deterministic and single-process.  It models node loss by
    deactivating a registered node and restoring its committed compact matrix
    shard from the in-memory recovery journal.  Recovery never creates an empty
    replacement matrix or changes the layout.
    """

    def __init__(
        self,
        layout: BlockLayout,
        preconditioner: BlockPreconditioner,
        *,
        order: Sequence[str] | None = None,
    ) -> None:
        layout.validate_partition()
        if preconditioner.layout.fingerprint() != layout.fingerprint():
            raise ValueError("preconditioner layout does not match runtime layout")
        if preconditioner.packed is None:
            raise ValueError("ShardRuntime currently requires compact 2x2 packed state")

        self.layout = layout
        self.preconditioner = preconditioner
        self.node_ids = list(layout.node_ids)
        self.order = list(order or self.node_ids)
        if sorted(self.order) != sorted(self.node_ids) or len(self.order) != len(self.node_ids):
            raise ValueError("order must be a permutation of layout node ids")

        self.nodes: dict[str, NodeState] = {}
        self.committed: dict[str, dict] = {}
        self.recovery_events: list[RecoveryEvent] = []
        self.sync_count = 0
        self.current_step = 0
        self.reset_count = 0
        self._cached_checksum = ""

        for node_id in self.node_ids:
            block_ids = layout.node_block_ids(node_id)
            block_interval = (
                (block_ids[0], block_ids[-1] + 1)
                if block_ids
                and block_ids == tuple(range(block_ids[0], block_ids[-1] + 1))
                else None
            )
            if block_ids and block_interval is not None:
                start_block, end_block = block_interval
                # A contiguous shard is a view into the canonical compact state;
                # this avoids counting the same active matrix twice.
                shard_packed = preconditioner.packed[start_block:end_block]
            elif block_ids:
                shard_packed = preconditioner.packed[list(block_ids)].copy()
            else:
                shard_packed = np.empty((0, 3), dtype=np.float64)
            self.nodes[node_id] = NodeState(
                node_id=node_id,
                block_ids=block_ids,
                shard_packed=shard_packed,
                block_interval=block_interval,
            )
        self.commit(0, reason="initialization")
        self._cached_checksum = self._compute_checksum()

    @property
    def checksum(self) -> str:
        return self._cached_checksum

    def node_checksum(self, node_id: str) -> str:
        node = self.nodes[node_id]
        if node.shard_packed is None:
            return hashlib.sha256(b"").hexdigest()[:24]
        return hashlib.sha256(node.shard_packed.tobytes()).hexdigest()[:24]

    def all_checksum(self) -> str:
        return self._compute_checksum()

    def _compute_checksum(self) -> str:
        digest = hashlib.sha256()
        for node_id in self.order:
            digest.update(node_id.encode())
            digest.update(self.node_checksum(node_id).encode())
        return digest.hexdigest()[:24]

    def commit(self, step: int, *, reason: str = "step") -> None:
        self.current_step = step
        for node_id in self.node_ids:
            node = self.nodes[node_id]
            if node.shard_packed is None:
                continue
            self.committed[node_id] = {
                "step": step,
                "reason": reason,
                "version": self.preconditioner.version,
                "packed": node.shard_packed.copy(),
                "checksum": self.node_checksum(node_id),
            }
        self._cached_checksum = self._compute_checksum()

    def update_matrix(self, packed: np.ndarray, step: int) -> None:
        self.preconditioner.replace_packed(packed, in_place=True)
        for node_id in self.node_ids:
            node = self.nodes[node_id]
            if node.shard_packed is None:
                continue
            if node.block_interval is None:
                node.shard_packed[:] = self.preconditioner.packed[list(node.block_ids)]
        self.commit(step, reason="matrix-update")

    def missing_nodes(self) -> list[str]:
        return [node_id for node_id in self.node_ids if not self.nodes[node_id].active]

    def barrier(self, step: int | None = None) -> None:
        self.sync_count += 1
        if step is not None:
            self.current_step = step
        missing = self.missing_nodes()
        if missing:
            raise NodeMissingError(f"missing active nodes before barrier: {missing}")

    def fail_node(self, node_id: str) -> None:
        if node_id not in self.nodes:
            raise KeyError(f"unknown node {node_id!r}")
        self.nodes[node_id].active = False

    def recover_node(self, node_id: str, step: int | None = None, reason: str = "node-disappearance") -> RecoveryEvent:
        snapshot = self.committed.get(node_id)
        if snapshot is None:
            self.reset_count += 1
            raise ShardRecoveryError(
                f"no committed shard state for {node_id}; refusing to reset the matrix"
            )

        node = self.nodes[node_id]
        restored = snapshot["packed"].copy()
        if restored.shape != node.shard_packed.shape:
            raise ShardRecoveryError("committed shard shape does not match fixed layout")
        node.shard_packed[...] = restored
        node.active = True
        node.last_step = int(step if step is not None else self.current_step)
        event = RecoveryEvent(
            step=int(step if step is not None else self.current_step),
            node_id=node_id,
            reason=reason,
            checksum=self.node_checksum(node_id),
        )
        self.recovery_events.append(event)
        self._cached_checksum = self._compute_checksum()
        return event

    def reconcile(self, step: int, *, recover: bool = True) -> list[RecoveryEvent]:
        self.current_step = step
        events: list[RecoveryEvent] = []
        for node_id in self.missing_nodes():
            if not recover:
                raise NodeMissingError(f"missing node {node_id}")
            events.append(self.recover_node(node_id, step))
        self.barrier(step)
        return events

    def apply_update(
        self,
        parameter: np.ndarray,
        gradient: np.ndarray,
        alpha: float,
        direction: Optional[np.ndarray] = None,
        *,
        use_native: bool = True,
    ) -> None:
        if parameter.shape != (self.layout.n_params,) or gradient.shape != parameter.shape:
            raise ValueError("parameter and gradient must match the layout")

        for node_id in self.order:
            node = self.nodes[node_id]
            if not node.active:
                raise NodeMissingError(f"node {node_id} is inactive")
            blocks = node.block_ids
            if not blocks:
                continue
            packed = node.shard_packed

            if node.block_interval is not None:
                start_block, end_block = node.block_interval
                start_coordinate = 2 * start_block
                end_coordinate = 2 * end_block
                grad_view = gradient[start_coordinate:end_coordinate]
                param_view = parameter[start_coordinate:end_coordinate]
                direction_view = (
                    direction[start_coordinate:end_coordinate] if direction is not None else None
                )
            else:
                # General round-robin/custom ownership: apply each fixed block
                # through the same current-matrix solver and write global slices.
                for block_id in blocks:
                    interval = self.layout.block_slice(block_id)
                    block_direction = self.preconditioner.solve_block(
                        block_id, gradient[interval]
                    )
                    if direction is not None:
                        direction[interval] = block_direction
                    parameter[interval] += alpha * block_direction
                continue

            if use_native and kernel_available():
                native_block_update(packed, grad_view, param_view, alpha, direction_view)
            else:
                BlockPreconditioner._numpy_update_2x2(
                    self.preconditioner,
                    packed,
                    grad_view,
                    param_view,
                    alpha,
                    direction_view,
                )
            node.last_step = self.current_step
