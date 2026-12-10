"""Deterministic preconditioned optimizer and ordinary clipping baseline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

from .layout import BlockLayout, contiguous_layout
from .matrix import BlockPreconditioner
from .numeric import l2_norm
from .runtime import RecoveryEvent, ShardRuntime
from .schedules import StepSchedule
from .sparse import SparseBlockShard, collect_sparse_shards


@dataclass
class StepResult:
    step: int
    alpha: float
    gradient_norm_before_clip: float
    clip_coefficient: float
    gradient_norm_after_clip: float
    update_norm: float
    parameter_norm: float
    matrix_version: int
    matrix_checksum: str
    zero_blocks: tuple[int, ...]
    sync_count: int
    recovery_events: list[RecoveryEvent] = field(default_factory=list)
    direction: Optional[np.ndarray] = None

    def metrics(self) -> dict:
        return {
            "step": self.step,
            "alpha": self.alpha,
            "gradient_norm_before_clip": self.gradient_norm_before_clip,
            "clip_coefficient": self.clip_coefficient,
            "gradient_norm_after_clip": self.gradient_norm_after_clip,
            "update_norm": self.update_norm,
            "parameter_norm": self.parameter_norm,
            "matrix_version": self.matrix_version,
            "matrix_checksum": self.matrix_checksum,
            "zero_blocks": list(self.zero_blocks),
            "sync_count": self.sync_count,
            "recovery_events": [event.to_dict() for event in self.recovery_events],
        }


class BlockPreconditionedOptimizer:
    def __init__(
        self,
        parameters: np.ndarray,
        layout: Optional[BlockLayout] = None,
        preconditioner: Optional[BlockPreconditioner] = None,
        schedule: Optional[StepSchedule] = None,
        *,
        max_grad_norm: Optional[float] = None,
        runtime: Optional[ShardRuntime] = None,
        use_native: bool = True,
        record_direction: bool = True,
    ) -> None:
        self.parameters = np.asarray(parameters, dtype=np.float64)
        if self.parameters.ndim != 1:
            raise ValueError("parameters must be a one-dimensional flattened vector")
        self.layout = layout or contiguous_layout(self.parameters.size, node_count=1)
        if self.layout.n_params != self.parameters.size:
            raise ValueError("layout length does not match parameters")
        self.preconditioner = preconditioner or BlockPreconditioner(self.layout)
        if self.preconditioner.layout.fingerprint() != self.layout.fingerprint():
            raise ValueError("preconditioner layout does not match optimizer layout")
        self.schedule = schedule or StepSchedule(
            learning_rate=0.02, minimum_learning_rate=0.02, warmup_steps=0, horizon=10**9,
            decay="constant",
        )
        self.max_grad_norm = max_grad_norm
        self.runtime = runtime
        self.use_native = use_native
        self.record_direction = record_direction
        self.step_count = 0

    def _clip_gradient(
        self, gradient: np.ndarray, norm_before: float
    ) -> tuple[np.ndarray, float, float]:
        if self.max_grad_norm is None or norm_before == 0.0:
            return gradient, 1.0, norm_before
        coefficient = min(1.0, float(self.max_grad_norm) / norm_before)
        if coefficient == 1.0:
            return gradient, 1.0, norm_before
        return gradient * coefficient, coefficient, norm_before * coefficient

    def step(
        self,
        gradient: Optional[np.ndarray] = None,
        step: Optional[int] = None,
        *,
        sparse_shards: Optional[Sequence[SparseBlockShard]] = None,
        alpha: Optional[float] = None,
        recover_missing_nodes: bool = True,
    ) -> StepResult:
        step_index = self.step_count if step is None else int(step)
        if sparse_shards is not None:
            gradient = collect_sparse_shards(
                self.layout, list(sparse_shards), check_ownership=self.runtime is not None
            )
        if gradient is None:
            raise ValueError("a gradient or sparse_shards is required")
        gradient = np.asarray(gradient, dtype=np.float64)
        if gradient.shape != self.parameters.shape:
            raise ValueError("gradient shape does not match parameters")

        recovery_events: list[RecoveryEvent] = []
        if self.runtime is not None:
            recovery_events = self.runtime.reconcile(
                step_index, recover=recover_missing_nodes
            )

        gradient_norm = l2_norm(gradient)
        clipped_gradient, clip_coefficient, norm_after = self._clip_gradient(
            gradient, gradient_norm
        )
        step_size = float(alpha if alpha is not None else self.schedule.step_size(step_index))
        direction = np.empty_like(self.parameters) if self.record_direction else None

        if self.runtime is not None:
            self.runtime.apply_update(
                self.parameters,
                clipped_gradient,
                step_size,
                direction,
                use_native=self.use_native,
            )
            sync_count = self.runtime.sync_count
            checksum = self.runtime.checksum
        else:
            self.preconditioner.apply_update(
                self.parameters,
                clipped_gradient,
                step_size,
                direction,
                use_native=self.use_native,
            )
            sync_count = 0
            checksum = self.preconditioner.checksum

        update_norm = (
            step_size * l2_norm(direction) if direction is not None else float("nan")
        )
        result = StepResult(
            step=step_index,
            alpha=step_size,
            gradient_norm_before_clip=gradient_norm,
            clip_coefficient=clip_coefficient,
            gradient_norm_after_clip=norm_after,
            update_norm=update_norm,
            parameter_norm=l2_norm(self.parameters),
            matrix_version=self.preconditioner.version,
            matrix_checksum=checksum,
            zero_blocks=self.preconditioner.zero_block_ids,
            sync_count=sync_count,
            recovery_events=recovery_events,
            direction=direction,
        )
        self.step_count += 1
        return result


@dataclass
class ClippingStepRecord:
    step: int
    gradient_norm: float
    clip_coefficient: float
    update_norm: float
    parameter_norm: float


class OrdinaryClippingPath:
    """The reference ordinary gradient-clipping plus SGD path."""

    def __init__(
        self,
        parameters: np.ndarray,
        learning_rate: float = 0.02,
        max_grad_norm: float = 1.0,
    ) -> None:
        self.parameters = np.asarray(parameters, dtype=np.float64)
        self.learning_rate = float(learning_rate)
        self.max_grad_norm = float(max_grad_norm)
        self.step_count = 0

    def step(self, gradient: np.ndarray, step: Optional[int] = None) -> ClippingStepRecord:
        step_index = self.step_count if step is None else int(step)
        gradient = np.asarray(gradient, dtype=np.float64)
        norm = l2_norm(gradient)
        coefficient = 1.0 if norm == 0.0 else min(1.0, self.max_grad_norm / norm)
        update = self.learning_rate * gradient * coefficient
        self.parameters[:] -= update
        record = ClippingStepRecord(
            step=step_index,
            gradient_norm=norm,
            clip_coefficient=coefficient,
            update_norm=float(self.learning_rate * coefficient * norm),
            parameter_norm=l2_norm(self.parameters),
        )
        self.step_count += 1
        return record
