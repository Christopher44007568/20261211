"""Precision configuration and tensor status accounting."""

from __future__ import annotations

from dataclasses import dataclass

import torch


SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


@dataclass(frozen=True)
class LowPrecisionConfig:
    """Configuration for a sharded low-precision linear layer.

    The default path rounds master FP32 operands to FP16, performs the dot
    products with FP32 accumulation, and stores the returned activation in
    FP16.  This keeps the low-precision operand contract and memory width while
    avoiding the extra output rounding from a low-precision accumulator.
    """

    dtype: torch.dtype = torch.float16
    accumulation_dtype: torch.dtype = torch.float32
    output_dtype: torch.dtype = torch.float16
    torch_threads: int = 1

    def __post_init__(self) -> None:
        if self.dtype not in SUPPORTED_DTYPES:
            raise ValueError(f"unsupported low-precision dtype: {self.dtype}")
        if self.accumulation_dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise ValueError("accumulation_dtype must be a floating torch dtype")
        if self.output_dtype not in SUPPORTED_DTYPES:
            raise ValueError(f"unsupported output dtype: {self.output_dtype}")
        if int(self.torch_threads) < 1:
            raise ValueError("torch_threads must be at least 1")

    @property
    def mixed_accumulation(self) -> bool:
        return self.accumulation_dtype != self.dtype


def tensor_status(tensor: torch.Tensor) -> dict[str, int | bool]:
    """Return element and non-finite counts in a shape/order-independent form."""
    element_count = int(tensor.numel())
    if element_count == 0:
        return {
            "element_count": 0,
            "finite_count": 0,
            "nan_count": 0,
            "positive_inf_count": 0,
            "negative_inf_count": 0,
            "all_finite": True,
        }
    nan_count = int(torch.isnan(tensor).sum().item())
    positive_inf = int(torch.isposinf(tensor).sum().item())
    negative_inf = int(torch.isneginf(tensor).sum().item())
    finite_count = int(torch.isfinite(tensor).sum().item())
    return {
        "element_count": element_count,
        "finite_count": finite_count,
        "nan_count": nan_count,
        "positive_inf_count": positive_inf,
        "negative_inf_count": negative_inf,
        "all_finite": finite_count == element_count,
    }
