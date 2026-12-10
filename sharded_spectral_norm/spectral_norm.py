"""Training layer wrapping a sharded weight with spectral normalization."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from .autograd import sharded_spectral_linear
from .backend import CollectiveBackend
from .power_iteration import (
    NUMERICAL_ZERO_EPS,
    init_singular_vectors,
    power_iterate,
)
from .sharding import ShardSpec


@dataclass
class _Snap:
    spec_identity: dict
    n_power_iterations: int
    eps: float
    seed: int


class ShardedSpectralNorm(nn.Module):
    """Spectral normalization for one worker's weight shard.

    The module owns the persistent buffers ``u`` and ``v`` with the layout
    implied by :class:`ShardSpec`. Every forward pass performs
    ``n_power_iterations`` power-iteration rounds and returns the normalized
    shard:

      * column sharding: output ``(rows, local_cols)`` = ``W_local / sigma``;
      * row sharding: output ``(local_rows, cols)`` = ``W_local / sigma``.

    For a linear layer compose it with :func:`sharded_spectral_linear`, which
    also wires the custom backward against the sharded input.
    """

    def __init__(self, spec: ShardSpec, backend: CollectiveBackend,
                 n_power_iterations: int = 1, dtype: torch.dtype = torch.float32,
                 device: "torch.device | str | None" = None,
                 eps: float = NUMERICAL_ZERO_EPS, seed: int = 0) -> None:
        super().__init__()
        if n_power_iterations < 0:
            raise ValueError("n_power_iterations must be >= 0")
        self.spec = spec
        self.backend = backend
        self.eps = eps
        self.seed = seed
        self.n_power_iterations = n_power_iterations
        device = torch.device(device) if device is not None else torch.device("cpu")
        u, v = init_singular_vectors(spec, device, dtype, seed=seed)
        self.register_buffer("u", u)
        self.register_buffer("v", v)
        self.register_buffer("sigma", torch.zeros((), dtype=torch.float64,
                                                   device=device))

    @property
    def snapshot(self) -> _Snap:
        return _Snap(self.spec.identity(), self.n_power_iterations,
                     self.eps, self.seed)

    def forward(self, weight_local: torch.Tensor) -> torch.Tensor:
        if tuple(weight_local.shape) != self.spec.local_shape:
            raise ValueError(
                f"weight shard {tuple(weight_local.shape)} does not match "
                f"spec local shape {self.spec.local_shape}")
        with torch.no_grad():
            self.u, self.v, sigma = power_iterate(
                weight_local, self.spec, self.backend, self.u, self.v,
                self.n_power_iterations, self.eps)
            self.sigma.copy_(sigma)
        scale = 1.0 if sigma.item() <= self.eps else 1.0 / float(sigma)
        return weight_local * scale

    def linear(self, weight_local: torch.Tensor,
               x_local: torch.Tensor) -> torch.Tensor:
        """Normalized linear map with correct sharded backward."""
        if tuple(weight_local.shape) != self.spec.local_shape:
            raise ValueError("weight shard shape does not match spec")
        return sharded_spectral_linear(
            weight_local, x_local, self.spec, self.backend,
            self.u, self.v, self.n_power_iterations, self.eps)

    def state_dict(self, *args, **kwargs):  # type: ignore[override]
        state = super().state_dict(*args, **kwargs)
        state["_snap"] = {
            "spec": self.spec.identity(),
            "n_power_iterations": self.n_power_iterations,
            "eps": self.eps,
            "seed": self.seed,
        }
        return state

    def load_state_dict(self, state_dict, strict: bool = True,  # type: ignore[override]
                        assign: bool = False):
        from .checkpoint import check_snapshot

        snap = state_dict.get("_snap")
        check_snapshot(snap, self.snapshot.spec_identity,
                       self.n_power_iterations, self.eps)
        payload = {k: val for k, val in state_dict.items() if k != "_snap"}
        return super().load_state_dict(payload, strict=strict, assign=assign)


def sharded_spectral_norm(weight_local: torch.Tensor, spec: ShardSpec,
                          backend: CollectiveBackend,
                          n_power_iterations: int = 1,
                          u: "torch.Tensor | None" = None,
                          v: "torch.Tensor | None" = None,
                          eps: float = NUMERICAL_ZERO_EPS
                          ) -> tuple[torch.Tensor, torch.Tensor,
                                     torch.Tensor, torch.Tensor]:
    """Functional one-shot normalization (no module / buffer ownership).

    Returns ``(normalized_weight, u, v, sigma)``; supply ``u``/``v`` from a
    previous call to continue the same estimator identity.
    """
    if u is None or v is None:
        u, v = init_singular_vectors(spec, weight_local.device,
                                     weight_local.dtype)
    u, v, sigma = power_iterate(weight_local, spec, backend, u, v,
                                n_power_iterations, eps)
    scale = 1.0 if sigma.item() <= eps else 1.0 / float(sigma)
    return weight_local * scale, u, v, sigma
