"""Convenience trainer wrapper for a gradient-penalty training term."""

from __future__ import annotations

from typing import Any, Optional

import torch
from torch import nn

from .core import GradientPenaltyResult, apply_parameter_gradients, gradient_penalty
from .workers import run_worker_gradient_penalty


class GradientPenaltyTrainer:
    """Compute GP and optionally write its parameter gradients."""

    def __init__(
        self,
        critic: nn.Module,
        *,
        coefficient: float = 1.0,
        target: float = 1.0,
        chunk_size: int | str = "auto",
        precision: str | torch.dtype = "auto",
        workers: int = 1,
        worker_mode: str = "contiguous",
        worker_backend: str = "sequential",
        seed: Optional[int] = 20261211,
    ) -> None:
        self.critic = critic
        self.coefficient = coefficient
        self.target = target
        self.chunk_size = chunk_size
        self.precision = precision
        self.workers = workers
        self.worker_mode = worker_mode
        self.worker_backend = worker_backend
        self.seed = seed

    def compute(
        self,
        real: Optional[torch.Tensor] = None,
        fake: Optional[torch.Tensor] = None,
        points: Optional[torch.Tensor] = None,
        *,
        alpha: Optional[torch.Tensor] = None,
        seed: Optional[int] = None,
    ) -> GradientPenaltyResult:
        effective_seed = self.seed if seed is None else seed
        options: dict[str, Any] = {
            "coefficient": self.coefficient,
            "target": self.target,
            "chunk_size": self.chunk_size,
            "precision": self.precision,
        }
        if self.workers > 1:
            return run_worker_gradient_penalty(
                self.critic,
                real,
                fake,
                points,
                workers=self.workers,
                mode=self.worker_mode,
                backend=self.worker_backend,
                seed=effective_seed,
                alpha=alpha,
                **options,
            )
        return gradient_penalty(
            self.critic,
            real,
            fake,
            points,
            alpha=alpha,
            seed=effective_seed,
            **options,
        )

    def attach_gradients(
        self,
        result: GradientPenaltyResult,
        *,
        accumulate: bool = False,
    ) -> None:
        apply_parameter_gradients(
            self.critic.parameters(),
            result.parameter_gradients,
            accumulate=accumulate,
        )

    def step(
        self,
        real: Optional[torch.Tensor] = None,
        fake: Optional[torch.Tensor] = None,
        points: Optional[torch.Tensor] = None,
        optimizer: Optional[torch.optim.Optimizer] = None,
        *,
        alpha: Optional[torch.Tensor] = None,
        seed: Optional[int] = None,
        accumulate_gradients: bool = False,
    ) -> GradientPenaltyResult:
        result = self.compute(real, fake, points, alpha=alpha, seed=seed)
        self.attach_gradients(result, accumulate=accumulate_gradients)
        if optimizer is not None:
            optimizer.step()
        return result
