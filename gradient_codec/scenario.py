"""Deterministic long-training gradient workload.

The workload deliberately combines dense varying gradients, exact zeros,
many sub-scale tiny values, finite extreme coordinates, and one non-finite
node event.  Every step is addressed by its step number, so retries and
replacement workers reproduce the same logical gradient.
"""

from __future__ import annotations

import math
import random
from array import array
from dataclasses import dataclass, field


def shard_bounds(parameter_count: int, worker_count: int) -> list[tuple[int, int]]:
    """Return balanced contiguous ``[start, end)`` shards."""
    if parameter_count <= 0:
        raise ValueError("parameter_count must be positive")
    if worker_count <= 0:
        raise ValueError("worker_count must be positive")

    base, remainder = divmod(parameter_count, worker_count)
    bounds: list[tuple[int, int]] = []
    start = 0
    for worker in range(worker_count):
        size = base + (1 if worker < remainder else 0)
        end = start + size
        bounds.append((start, end))
        start = end
    return bounds


@dataclass
class ScenarioEvent:
    step: int
    worker: int
    kind: str
    indices: tuple[int, ...] = field(default_factory=tuple)
    detail: str = ""


class GradientScenario:
    def __init__(
        self,
        seed: int = 20261211,
        parameter_count: int = 4096,
        worker_count: int = 4,
        tiny_probability: float = 0.42,
        zero_modulus: int = 17,
        anomaly_steps: tuple[int, ...] = (20, 60, 110, 160, 210, 260, 299),
        nan_steps: tuple[int, ...] = (100,),
    ) -> None:
        if not 0.0 <= tiny_probability <= 1.0:
            raise ValueError("tiny_probability must be in [0, 1]")
        self.seed = int(seed)
        self.parameter_count = int(parameter_count)
        self.worker_count = int(worker_count)
        self.tiny_probability = float(tiny_probability)
        self.zero_modulus = int(zero_modulus)
        self.anomaly_steps = tuple(int(step) for step in anomaly_steps)
        self.nan_steps = tuple(int(step) for step in nan_steps)
        self.bounds = shard_bounds(parameter_count, worker_count)

    def events_for_step(self, step: int) -> list[ScenarioEvent]:
        events: list[ScenarioEvent] = []
        if step in self.anomaly_steps:
            worker = (step // 40) % self.worker_count
            start, end = self.bounds[worker]
            width = min(3, max(1, (end - start) // 16))
            indices = tuple(start + (step + k * 37) % (end - start) for k in range(width))
            events.append(
                ScenarioEvent(
                    step=step,
                    worker=worker,
                    kind="extreme_coordinates",
                    indices=indices,
                    detail="finite outlier block injected",
                )
            )
        if step in self.nan_steps:
            worker = (step // 25) % self.worker_count
            start, end = self.bounds[worker]
            index = start + (step * 13) % (end - start)
            events.append(
                ScenarioEvent(
                    step=step,
                    worker=worker,
                    kind="non_finite_gradient",
                    indices=(index,),
                    detail="worker emitted NaN; guard replaces it before encoding",
                )
            )
        return events

    def gradient(self, step: int) -> array[float]:
        """Generate the raw gradient for a one-based training step."""
        if step < 1:
            raise ValueError("step is one-based")
        rng = random.Random(
            (self.seed * 1_000_003 + step * 97_123 + 0x9E3779B9) & 0xFFFFFFFF
        )
        result = array("d", [0.0]) * self.parameter_count

        for index in range(self.parameter_count):
            # Rotating exact-zero coordinates prevent one fixed mask from
            # becoming a special case for the codec.
            if (index + 3 * step) % self.zero_modulus == 0:
                result[index] = 0.0
                continue

            category = rng.random()
            if category < self.tiny_probability:
                sign = -1.0 if rng.random() < 0.5 else 1.0
                magnitude = 10.0 ** rng.uniform(-9.0, -3.0)
                result[index] = sign * magnitude
                continue

            slow_wave = 0.34 * math.sin(0.013 * index + 0.17 * step)
            cross_wave = 0.18 * math.cos(0.007 * index - 0.11 * step)
            noise = rng.gauss(0.0, 0.075)
            result[index] = slow_wave + cross_wave + noise

        for event in self.events_for_step(step):
            if event.kind == "extreme_coordinates":
                for position, index in enumerate(event.indices):
                    sign = -1.0 if (step + position) % 2 else 1.0
                    result[index] = sign * (1.0e3 + rng.random() * 1.0e5)
            elif event.kind == "non_finite_gradient":
                for index in event.indices:
                    result[index] = float("nan")

        return result
