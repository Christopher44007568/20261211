from __future__ import annotations

import os

import torch
from torch.autograd import Function
from torch.utils.cpp_extension import load

_EXT = None


def _extension():
    global _EXT
    if _EXT is not None:
        return _EXT

    root = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
    csrc = os.path.join(root, "csrc")
    sources = [
        os.path.join(csrc, "binding.cpp"),
        os.path.join(csrc, "cpu_kernel.cpp"),
    ]
    extra_cflags = ["-O3"]
    if os.name == "posix":
        extra_cflags.append("-fopenmp")
    extra_cuda_cflags = ["-O3"]

    if torch.cuda.is_available() and torch.utils.cpp_extension.CUDA_HOME is not None:
        sources.append(os.path.join(csrc, "cuda_kernel.cu"))
        extra_cflags.append("-DWITH_CUDA")
        extra_cuda_cflags.append("-DWITH_CUDA")

    _EXT = load(
        name="fused_silu_residual_ext",
        sources=sources,
        extra_cflags=extra_cflags,
        extra_cuda_cflags=extra_cuda_cflags,
        verbose=os.environ.get("FUSED_SILU_VERBOSE", "0") == "1",
    )
    return _EXT


class FusedSiLUResidual(Function):
    """Compute y = silu(x) + residual with a single fused kernel pass.

    The backward kernel returns grad_x = grad_y * silu'(x) and
    grad_residual = grad_y. No activation approximation or scratch storage is
    used, and every element is processed exactly once, including odd-sized
    tails.
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        ext = _extension()
        ctx.save_for_backward(x)
        return ext.forward(x, residual)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (x,) = ctx.saved_tensors
        ext = _extension()
        grad_x, grad_residual = ext.backward(x, grad_output)
        return grad_x, grad_residual


def fused_silu_residual(x: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
    return FusedSiLUResidual.apply(x, residual)
