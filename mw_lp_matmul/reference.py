"""Single-machine floating-point reference helpers."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def float_reference_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Ordinary single-worker FP32 linear reference.

    The weight layout matches ``torch.nn.Linear``: ``(out_features, in_features)``
    and the operation is ``x @ weight.T + bias``.
    """
    if x.shape[-1] != weight.shape[1]:
        raise ValueError(
            f"in_features mismatch: x has {x.shape[-1]}, weight has {weight.shape[1]}"
        )
    return F.linear(x.to(torch.float32), weight.to(torch.float32), bias)


def random_linear_pair(
    in_features: int,
    out_features: int,
    *,
    seed: int,
    dtype: torch.dtype = torch.float32,
    bias: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Create deterministic FP32 reference parameters for a test case."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    weight = torch.randn((out_features, in_features), generator=generator, dtype=dtype)
    if bias:
        bias_tensor = torch.randn((out_features,), generator=generator, dtype=dtype)
    else:
        bias_tensor = None
    return weight, bias_tensor
