"""Sparsification modules for elementwise gates and token batches."""

from __future__ import annotations

from typing import Optional

import torch
from torch import nn

from .autograd import sparse_apply_tokens, sparse_topk_mask
from .topk import topk_mask


class GatedTopK(nn.Module):
    """Elementwise gate selecting the top-k activations in every row.

    Gate parameters learn through the linear projection. The final discrete
    selection itself is non-differentiable and is applied by the custom
    autograd function.
    """

    def __init__(self, features: int, k: int, score_grad: bool = False):
        super().__init__()
        if features <= 0:
            raise ValueError(f"features must be positive, got {features}")
        if k < 0:
            raise ValueError(f"k must be non-negative, got {k}")
        self.features = int(features)
        self.k = min(int(k), features)
        self.score_grad = bool(score_grad)
        self.gate = nn.Linear(features, features)

    def forward(self, activations: torch.Tensor) -> torch.Tensor:
        if activations.shape[-1] != self.features:
            raise ValueError(
                f"expected last dimension {self.features}, got {activations.shape[-1]}"
            )
        scores = self.gate(activations)
        return sparse_topk_mask(activations, scores, self.k, self.score_grad)

    def selection_mask(self, activations: torch.Tensor) -> torch.Tensor:
        """Deterministic boolean mask without applying it to activations."""
        with torch.no_grad():
            scores = self.gate(activations)
            return topk_mask(scores, self.k)

    def extra_repr(self) -> str:
        return f"features={self.features}, k={self.k}, score_grad={self.score_grad}"


class TokenGate(nn.Module):
    """Project each token feature vector to a single scalar score."""

    def __init__(self, features: int):
        super().__init__()
        self.projection = nn.Linear(features, 1)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        if tokens.ndim != 2:
            raise ValueError(
                f"tokens must be 2-D (num_tokens, features), got {tuple(tokens.shape)}"
            )
        return self.projection(tokens).squeeze(-1)


class SparseBlock(nn.Module):
    """Token-level block that computes an expensive module on selected rows.

    Selected tokens are gathered into a compact batch, processed with the full
    feature width and scattered back to their original rows. With
    ``residual=True`` every dropped token keeps an identity gradient path.
    """

    def __init__(
        self,
        module: nn.Module,
        k: int,
        gate: Optional[nn.Module] = None,
        residual: bool = False,
    ):
        super().__init__()
        if k < 0:
            raise ValueError(f"k must be non-negative, got {k}")
        self.module = module
        self.k = int(k)
        self.gate = gate
        self.residual = residual

    def forward(
        self, tokens: torch.Tensor, token_scores: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if token_scores is None:
            if self.gate is None:
                raise ValueError(
                    "token_scores are required when SparseBlock has no gate module"
                )
            token_scores = self.gate(tokens)
        return sparse_apply_tokens(
            tokens,
            token_scores,
            self.k,
            self.module,
            residual=self.residual,
        )
