"""Deterministic parameter step-size schedules."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class StepSchedule:
    learning_rate: float = 0.05
    minimum_learning_rate: float = 0.005
    warmup_steps: int = 0
    horizon: int = 500
    decay: str = "cosine"

    def __post_init__(self) -> None:
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.minimum_learning_rate < 0 or self.minimum_learning_rate > self.learning_rate:
            raise ValueError("minimum_learning_rate is invalid")
        if self.warmup_steps < 0 or self.horizon <= 0:
            raise ValueError("warmup_steps and horizon are invalid")
        if self.decay not in {"constant", "cosine", "linear"}:
            raise ValueError("decay must be constant, cosine, or linear")

    def step_size(self, step: int) -> float:
        if step < 0:
            raise ValueError("step must be non-negative")
        if step < self.warmup_steps:
            return self.learning_rate * (step + 1) / max(1, self.warmup_steps)

        if self.decay == "constant":
            return self.learning_rate

        progress = min(1.0, (step - self.warmup_steps) / max(1, self.horizon - self.warmup_steps))
        span = self.learning_rate - self.minimum_learning_rate
        if self.decay == "linear":
            return self.learning_rate - span * progress
        return self.minimum_learning_rate + 0.5 * span * (1.0 + np.cos(np.pi * progress))

    def precompute(self) -> np.ndarray:
        return np.asarray([self.step_size(step) for step in range(self.horizon)], dtype=np.float64)


class ConstantSchedule(StepSchedule):
    def __init__(self, learning_rate: float = 0.02) -> None:
        super().__init__(learning_rate=learning_rate, decay="constant", horizon=10**9)
