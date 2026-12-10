"""Fused SiLU + residual kernel with a torch.autograd integration."""

from .core import FusedSiLUResidual, fused_silu_residual

__all__ = ["FusedSiLUResidual", "fused_silu_residual"]
