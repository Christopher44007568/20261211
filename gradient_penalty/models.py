"""Small critic used by examples and the built-in acceptance checks."""

from __future__ import annotations

import torch
from torch import nn


class MLPCritic(nn.Module):
    """A scalar MLP critic accepting ``[batch, input_dim]``."""

    def __init__(
        self,
        input_dim: int,
        hidden_sizes: tuple[int, ...] | list[int] = (64, 64),
        output_dim: int = 1,
        activation: type[nn.Module] = nn.Tanh,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        previous_dim = int(input_dim)
        for hidden_dim in hidden_sizes:
            layers.append(nn.Linear(previous_dim, int(hidden_dim)))
            layers.append(activation())
            previous_dim = int(hidden_dim)
        layers.append(nn.Linear(previous_dim, output_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        scores = self.network(inputs)
        if scores.shape[-1] == 1:
            scores = scores.squeeze(-1)
        return scores
