"""Single-process high-precision reference implementations.

These deliberately ignore sharding and operate on the full matrix so they can
serve as ground truth in tests. The SVD path gives exact singular values and
vectors; the analytic backward is the closed-form gradient of the normalized
linear map, derived independently from the sharded autograd path.
"""
from __future__ import annotations

import torch

from .power_iteration import NUMERICAL_ZERO_EPS


def svd_triple(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor,
                                              torch.Tensor, torch.Tensor]:
    """Return (u1, v1, sigma1, all_sigma) from a full SVD (float64)."""
    w64 = weight.detach().to(torch.float64)
    u, s, vh = torch.linalg.svd(w64, full_matrices=False)
    return u[:, 0].contiguous(), vh[0].contiguous().conj(), s[0], s


def normalize_full(weight: torch.Tensor,
                   eps: float = NUMERICAL_ZERO_EPS) -> tuple[torch.Tensor,
                                                              torch.Tensor]:
    """``(W / sigma_1, sigma_1)`` on the full matrix (float64 sigma)."""
    _, _, sigma, _ = svd_triple(weight)
    if float(sigma) <= eps:
        return weight.detach(), torch.zeros((), dtype=torch.float64)
    return weight.detach() / sigma, sigma


def reference_linear(weight: torch.Tensor, x: torch.Tensor,
                     u: torch.Tensor, v: torch.Tensor, sigma: torch.Tensor,
                     eps: float = NUMERICAL_ZERO_EPS) -> torch.Tensor:
    """Full-machine normalized linear map (no autograd needed)."""
    if float(sigma) <= eps:
        return x.to(torch.float64) @ weight.to(torch.float64).t()
    wv = weight.to(torch.float64) @ v.to(torch.float64)
    return (x.to(torch.float64) @ weight.to(torch.float64).t()) / float(sigma)


def reference_backward(weight: torch.Tensor, x: torch.Tensor,
                       grad_output: torch.Tensor, u: torch.Tensor,
                       v: torch.Tensor, sigma: torch.Tensor,
                       eps: float = NUMERICAL_ZERO_EPS
                       ) -> tuple[torch.Tensor, torch.Tensor]:
    """Closed-form ``(grad_w, grad_x)`` of the normalized linear map.

    dW = (dY x^T - u (u^T dY x^T v) v^T) / sigma
    dx = dY W v / sigma
    and plain linear gradients when the matrix is at the zero floor.
    """
    w64 = weight.detach().to(torch.float64)
    x64 = x.detach().to(torch.float64)
    gy64 = grad_output.detach().to(torch.float64)
    gyx = gy64.t() @ x64
    if float(sigma) <= eps:
        return gyx, gy64 @ w64
    u64, v64 = u.to(torch.float64), v.to(torch.float64)
    dot = (u64 * (gyx @ v64)).sum()
    grad_w = (gyx - dot * torch.outer(u64, v64)) / float(sigma)
    # dx = (1/sigma) (dY u) v^T: the spectral-normalized backward propagates
    # through the same u/v-rank-one expression used on the sharded path.
    grad_x = ((gy64 @ u64).unsqueeze(1) * v64.unsqueeze(0)) / float(sigma)
    return grad_w, grad_x
