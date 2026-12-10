"""Deterministic synthetic data and a small linear-regression model.

Everything in this module is pure Python and addressed by an explicit seed,
so downstream mini-batch gradients are bit-identical across runs and across
restarts.
"""

from __future__ import annotations

import random


class SyntheticData:
    """A reproducible regression data set ``X`` (with bias column) and ``y``."""

    def __init__(
        self,
        num_samples: int,
        dimension: int,
        seed: int,
        bias_column: bool = True,
        label_noise: float = 0.01,
    ) -> None:
        if num_samples <= 0 or dimension <= 0:
            raise ValueError("num_samples and dimension must be positive")
        rng = random.Random(seed)
        self._seed = int(seed)
        self._num_samples = int(num_samples)
        self._feature_dimension = int(dimension)
        self._label_noise = float(label_noise)
        self.dimension = dimension + (1 if bias_column else 0)
        self.bias_column = bias_column
        # Correlated features with fixed scales keep gradients well behaved.
        self.x: list[list[float]] = []
        for _ in range(num_samples):
            row = [rng.gauss(0.0, 1.0 + 0.1 * j) for j in range(dimension)]
            if bias_column:
                row.append(1.0)
            self.x.append(row)
        self.true_weights = [
            rng.uniform(-1.0, 1.0) for _ in range(self.dimension)
        ]
        noise_sigma = float(label_noise)
        self.y = [
            sum(xi * wi for xi, wi in zip(row, self.true_weights))
            + (noise_sigma * rng.gauss(0.0, 1.0) if noise_sigma > 0 else 0.0)
            for row in self.x
        ]

    def shard(self, worker_id: int, num_workers: int) -> list[int]:
        """Return deterministic contiguous sample indices for one worker."""
        if not 0 <= worker_id < num_workers:
            raise ValueError("worker_id out of range")
        return list(range(worker_id, len(self.x), num_workers))


class LinearModel:
    """Plain linear model with MSE loss and an explicit weight vector."""

    def __init__(self, dimension: int, weights: list[float] | None = None) -> None:
        if dimension <= 0:
            raise ValueError("dimension must be positive")
        self.dimension = dimension
        self.weights = list(weights) if weights is not None else [0.0] * dimension
        if len(self.weights) != dimension:
            raise ValueError("weights length does not match dimension")

    def predict(self, row: list[float]) -> float:
        return sum(xi * wi for xi, wi in zip(row, self.weights))

    def loss(self, data: SyntheticData, indices: list[int]) -> float:
        total = 0.0
        for index in indices:
            residual = self.predict(data.x[index]) - data.y[index]
            total += residual * residual
        return total / max(1, len(indices))


def mini_batch_gradient(
    model: LinearModel, data: SyntheticData, indices: list[int]
) -> list[float]:
    """Return the deterministic mean MSE gradient over a mini-batch.

    Coordinate accumulation order is fixed (index order, then coordinate
    order), so identical ``(weights, data, indices)`` always produce the same
    floating-point result. An empty batch or a perfectly fitted batch yields
    an all-zero gradient, which the noise layer is still required to perturb.
    """
    dimension = model.dimension
    gradient = [0.0] * dimension
    batch_size = len(indices)
    if batch_size == 0:
        return gradient
    scale = 2.0 / batch_size
    for index in indices:
        row = data.x[index]
        residual = sum(xi * wi for xi, wi in zip(row, model.weights)) - data.y[index]
        factor = scale * residual
        for coordinate in range(dimension):
            gradient[coordinate] += factor * row[coordinate]
    return gradient
