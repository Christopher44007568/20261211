"""Deterministic blocked-quadratic trajectories and high-precision oracle."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .layout import BlockLayout, contiguous_layout
from .matrix import BlockPreconditioner
from .optimizer import BlockPreconditionedOptimizer
from .runtime import ShardRuntime
from .schedules import StepSchedule


def _spd_packed(rng: np.random.Generator, block_count: int) -> np.ndarray:
    packed = np.empty((block_count, 3), dtype=np.float64)
    packed[:, 0] = rng.uniform(0.70, 2.40, size=block_count)
    packed[:, 2] = rng.uniform(0.70, 2.40, size=block_count)
    packed[:, 1] = (
        rng.uniform(-0.32, 0.32, size=block_count)
        * np.minimum(packed[:, 0], packed[:, 2])
    )
    return packed


@dataclass
class BlockQuadraticProblem:
    n_params: int = 2048
    horizon: int = 500
    seed: int = 42
    node_count: int = 4
    drift_step: Optional[int] = 250

    def __post_init__(self) -> None:
        if self.n_params <= 0 or self.n_params % 2:
            raise ValueError("trajectory fixture requires a positive even parameter count")
        if self.horizon <= 0:
            raise ValueError("horizon must be positive")
        if self.node_count <= 0:
            raise ValueError("node_count must be positive")

        self.layout: BlockLayout = contiguous_layout(self.n_params, self.node_count, 2)
        self.block_count = self.n_params // 2
        rng = np.random.default_rng(self.seed)
        self.base_packed = _spd_packed(rng, self.block_count)
        drift_rng = np.random.default_rng(self.seed + 1009)
        self.drift_packed = _spd_packed(drift_rng, self.block_count)

        candidate = {0, self.block_count // 2, self.block_count - 1}
        self.zero_block_ids = tuple(sorted(block for block in candidate if 0 <= block < self.block_count))
        for packed in (self.base_packed, self.drift_packed):
            packed[list(self.zero_block_ids), :] = 0.0

        target_rng = np.random.default_rng(self.seed + 2003)
        self.target0 = target_rng.normal(scale=0.045, size=self.n_params)
        initial_rng = np.random.default_rng(self.seed + 3007)
        self.theta0 = initial_rng.normal(scale=0.06, size=self.n_params)
        self.schedule = StepSchedule(
            learning_rate=0.16,
            minimum_learning_rate=0.015,
            warmup_steps=10,
            horizon=self.horizon,
            decay="cosine",
        )

    def packed_at(self, step: int) -> np.ndarray:
        if self.drift_step is not None and step >= self.drift_step:
            return self.drift_packed
        return self.base_packed

    def target(self, step: int) -> np.ndarray:
        factor = 0.85 + 0.15 * np.cos(2.0 * np.pi * step / max(1, self.horizon))
        return self.target0 * factor

    def gradient(self, theta: np.ndarray, step: int) -> np.ndarray:
        packed = self.packed_at(step)
        blocks = theta.reshape(self.block_count, 2)
        target = self.target(step).reshape(self.block_count, 2)
        a = packed[:, 0]
        off = packed[:, 1]
        c = packed[:, 2]
        gradient = np.empty_like(blocks)
        gradient[:, 0] = a * blocks[:, 0] + off * blocks[:, 1] - target[:, 0]
        gradient[:, 1] = off * blocks[:, 0] + c * blocks[:, 1] - target[:, 1]
        return gradient.reshape(self.n_params)

    def loss(self, theta: np.ndarray, step: int) -> float:
        packed = self.packed_at(step)
        blocks = theta.reshape(self.block_count, 2)
        target = self.target(step).reshape(self.block_count, 2)
        h0 = packed[:, 0] * blocks[:, 0] + packed[:, 1] * blocks[:, 1]
        h1 = packed[:, 1] * blocks[:, 0] + packed[:, 2] * blocks[:, 1]
        quadratic = 0.5 * float(np.sum(blocks[:, 0] * h0 + blocks[:, 1] * h1))
        linear = float(np.sum(blocks[:, 0] * target[:, 0] + blocks[:, 1] * target[:, 1]))
        return quadratic - linear


@dataclass
class OracleTrajectory:
    parameters: np.ndarray
    directions: np.ndarray
    alphas: np.ndarray
    losses: np.ndarray


def run_high_precision_oracle(problem: BlockQuadraticProblem) -> OracleTrajectory:
    """Run the same block recurrence in 80-bit long double where available."""
    dtype = np.longdouble
    theta = problem.theta0.astype(dtype).copy()
    parameter_trace: list[np.ndarray] = []
    direction_trace: list[np.ndarray] = []
    alpha_trace: list[float] = []
    loss_trace: list[float] = []

    for step in range(problem.horizon):
        packed = problem.packed_at(step).astype(dtype)
        target = problem.target(step).astype(dtype)
        blocks = theta.reshape(problem.block_count, 2)
        target_blocks = target.reshape(problem.block_count, 2)
        a = packed[:, 0]
        off = packed[:, 1]
        c = packed[:, 2]
        g0 = a * blocks[:, 0] + off * blocks[:, 1] - target_blocks[:, 0]
        g1 = off * blocks[:, 0] + c * blocks[:, 1] - target_blocks[:, 1]
        zero = (a == 0.0) & (off == 0.0) & (c == 0.0)
        determinant = a * c - off * off
        inverse = 1.0 / np.where(zero, dtype(1.0), determinant)
        d0 = -(c * g0 - off * g1) * inverse
        d1 = -(-off * g0 + a * g1) * inverse
        d0 = np.where(zero, -g0, d0)
        d1 = np.where(zero, -g1, d1)
        direction = np.stack((d0, d1), axis=1).reshape(problem.n_params)
        alpha = dtype(problem.schedule.step_size(step))
        theta += alpha * direction

        parameter_trace.append(theta.copy())
        direction_trace.append(direction.copy())
        alpha_trace.append(float(alpha))
        loss_trace.append(problem.loss(theta.astype(np.float64), step))

    return OracleTrajectory(
        parameters=np.asarray(parameter_trace, dtype=dtype),
        directions=np.asarray(direction_trace, dtype=dtype),
        alphas=np.asarray(alpha_trace, dtype=np.float64),
        losses=np.asarray(loss_trace, dtype=np.float64),
    )


@dataclass
class PackageTrajectory:
    parameters: np.ndarray
    directions: np.ndarray
    alphas: np.ndarray
    losses: np.ndarray
    results: list[dict]
    runtime: Optional[ShardRuntime]
    optimizer: BlockPreconditionedOptimizer


def run_package_trajectory(
    problem: BlockQuadraticProblem,
    *,
    sharded: bool = False,
    fault_step: Optional[int] = None,
    fault_node: Optional[str] = None,
    order: Optional[tuple[str, ...]] = None,
    use_native: bool = True,
) -> PackageTrajectory:
    parameters = problem.theta0.copy()
    preconditioner = BlockPreconditioner(
        problem.layout, packed=problem.base_packed.copy()
    )
    runtime = ShardRuntime(problem.layout, preconditioner, order=order) if sharded else None
    optimizer = BlockPreconditionedOptimizer(
        parameters,
        problem.layout,
        preconditioner,
        schedule=problem.schedule,
        runtime=runtime,
        use_native=use_native,
    )

    parameter_trace: list[np.ndarray] = []
    direction_trace: list[np.ndarray] = []
    alpha_trace: list[float] = []
    loss_trace: list[float] = []
    results: list[dict] = []

    for step in range(problem.horizon):
        if problem.drift_step is not None and step == problem.drift_step:
            drifted = problem.drift_packed.copy()
            if runtime is not None:
                runtime.update_matrix(drifted, step)
            else:
                preconditioner.replace_packed(drifted)

        if fault_step is not None and step == fault_step and runtime is not None:
            runtime.fail_node(fault_node or runtime.node_ids[1])

        gradient = problem.gradient(optimizer.parameters, step)
        result = optimizer.step(gradient, step=step)
        parameter_trace.append(optimizer.parameters.copy())
        direction_trace.append(result.direction.copy())
        alpha_trace.append(result.alpha)
        loss_trace.append(problem.loss(optimizer.parameters, step))
        results.append(result.metrics())

    return PackageTrajectory(
        parameters=np.asarray(parameter_trace, dtype=np.float64),
        directions=np.asarray(direction_trace, dtype=np.float64),
        alphas=np.asarray(alpha_trace, dtype=np.float64),
        losses=np.asarray(loss_trace, dtype=np.float64),
        results=results,
        runtime=runtime,
        optimizer=optimizer,
    )


def trace_max_abs_error(actual: np.ndarray, oracle: np.ndarray) -> tuple[float, int]:
    actual_array = np.asarray(actual, dtype=np.longdouble)
    oracle_array = np.asarray(oracle, dtype=np.longdouble)
    if actual_array.shape != oracle_array.shape:
        raise ValueError("trace shapes differ")
    errors = np.max(np.abs(actual_array - oracle_array), axis=1)
    step = int(np.argmax(errors))
    return float(errors[step]), step
