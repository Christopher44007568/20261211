"""PyTorch modules built on the per-channel QAT core."""

from __future__ import annotations

import math
from typing import Optional, Tuple, Union

import torch
from torch import nn
from torch.nn import functional as F

from .quantization import (
    DEFAULT_CHANNEL_BLOCK,
    DEFAULT_ELEMENT_BLOCK,
    QuantSpec,
    QuantizationResult,
    compute_per_channel_scale,
    qat_quantize,
    quantize_per_channel,
)


class PerChannelQuantizer(nn.Module):
    """Holds one scale parameter per output channel and applies QAT fake quant.

    The scale may be initialized from the current weight's absolute maximum,
    from ones, or from an explicit tensor.  ``scale=0`` is a supported value.
    The forward uses a differentiable straight-through quantization node.
    """

    def __init__(
        self,
        num_channels: int,
        spec: Optional[QuantSpec] = None,
        scale: Optional[torch.Tensor] = None,
        *,
        learnable_scale: bool = True,
        backend: str = "auto",
        channel_block: int = DEFAULT_CHANNEL_BLOCK,
        element_block: int = DEFAULT_ELEMENT_BLOCK,
        enforce_nonnegative: bool = True,
    ) -> None:
        super().__init__()
        self.num_channels = int(num_channels)
        self.spec = spec or QuantSpec()
        self.backend = backend
        self.channel_block = int(channel_block)
        self.element_block = int(element_block)
        self.enforce_nonnegative = bool(enforce_nonnegative)

        if scale is None:
            scale_tensor = torch.ones(self.num_channels, dtype=torch.float32)
        else:
            scale_tensor = torch.as_tensor(scale).detach().clone()
            if scale_tensor.shape != (self.num_channels,):
                raise ValueError(
                    f"scale must have shape ({self.num_channels},), got {tuple(scale_tensor.shape)}"
                )

        if learnable_scale:
            self.scale = nn.Parameter(scale_tensor)
        else:
            self.register_buffer("scale", scale_tensor)

    def effective_scale(self) -> torch.Tensor:
        if self.enforce_nonnegative:
            return self.scale.clamp_min(0.0)
        return self.scale

    @torch.no_grad()
    def reset_scale_from_weight(self, weight: torch.Tensor) -> None:
        new_scale = compute_per_channel_scale(weight, self.spec).to(
            dtype=self.scale.dtype, device=self.scale.device
        )
        if isinstance(self.scale, nn.Parameter):
            self.scale.copy_(new_scale)
        else:
            self.scale.copy_(new_scale)

    def quantize(self, weight: torch.Tensor) -> QuantizationResult:
        return quantize_per_channel(
            weight,
            self.effective_scale().detach(),
            self.spec,
            backend=self.backend,
            channel_block=self.channel_block,
            element_block=self.element_block,
        )

    def forward_result(self, weight: torch.Tensor) -> QuantizationResult:
        return qat_quantize(
            weight,
            self.effective_scale(),
            self.spec,
            backend=self.backend,
            channel_block=self.channel_block,
            element_block=self.element_block,
        )

    def forward(self, weight: torch.Tensor) -> torch.Tensor:
        return self.forward_result(weight).dequantized


class QuantizedLinear(nn.Module):
    """Drop-in linear layer whose weight is quantized per output channel."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        *,
        bits: int = 8,
        scale_init: str = "absmax",
        learnable_scale: bool = True,
        backend: str = "auto",
        channel_block: int = DEFAULT_CHANNEL_BLOCK,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.spec = QuantSpec(bits=bits, channel_dim=0)
        self.weight = nn.Parameter(
            torch.empty(self.out_features, self.in_features, dtype=torch.float32)
        )
        if bias:
            self.bias = nn.Parameter(torch.empty(self.out_features, dtype=torch.float32))
        else:
            self.register_parameter("bias", None)

        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            bound = 1.0 / math.sqrt(self.in_features)
            nn.init.uniform_(self.bias, -bound, bound)

        if scale_init == "absmax":
            initial_scale = compute_per_channel_scale(self.weight, self.spec)
        elif scale_init == "ones":
            initial_scale = torch.ones(self.out_features, dtype=torch.float32)
        elif scale_init == "zero":
            initial_scale = torch.zeros(self.out_features, dtype=torch.float32)
        else:
            raise ValueError("scale_init must be 'absmax', 'ones', or 'zero'")

        self.quantizer = PerChannelQuantizer(
            self.out_features,
            self.spec,
            scale=initial_scale,
            learnable_scale=learnable_scale,
            backend=backend,
            channel_block=channel_block,
        )

    def quantized_weight(self) -> QuantizationResult:
        return self.quantizer.quantize(self.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        quantized_weight = self.quantizer.forward_result(self.weight).dequantized
        return F.linear(x, quantized_weight, self.bias)


class QuantizedConv2d(nn.Module):
    """Conv2d with per-output-channel weight quantization."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Union[int, Tuple[int, int]],
        stride: Union[int, Tuple[int, int]] = 1,
        padding: Union[int, Tuple[int, int], str] = 0,
        dilation: Union[int, Tuple[int, int]] = 1,
        groups: int = 1,
        bias: bool = True,
        padding_mode: str = "zeros",
        *,
        bits: int = 8,
        backend: str = "auto",
        channel_block: int = DEFAULT_CHANNEL_BLOCK,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            bias=bias,
            padding_mode=padding_mode,
        )
        self.spec = QuantSpec(bits=bits, channel_dim=0)
        initial_scale = compute_per_channel_scale(self.conv.weight, self.spec)
        self.quantizer = PerChannelQuantizer(
            out_channels,
            self.spec,
            scale=initial_scale,
            backend=backend,
            channel_block=channel_block,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        quantized_weight = self.quantizer.forward_result(self.conv.weight).dequantized
        return F.conv2d(
            x,
            quantized_weight,
            self.conv.bias,
            stride=self.conv.stride,
            padding=self.conv.padding,
            dilation=self.conv.dilation,
            groups=self.conv.groups,
        )


class QATMLP(nn.Module):
    """Small deterministic QAT MLP used by training, checkpoint, and benchmarks."""

    def __init__(
        self,
        in_features: int = 32,
        hidden_features: int = 64,
        out_features: int = 8,
        *,
        bits: int = 8,
        backend: str = "auto",
        channel_block: int = DEFAULT_CHANNEL_BLOCK,
    ) -> None:
        super().__init__()
        self.fc1 = QuantizedLinear(
            in_features,
            hidden_features,
            bits=bits,
            backend=backend,
            channel_block=channel_block,
        )
        self.fc2 = QuantizedLinear(
            hidden_features,
            out_features,
            bits=bits,
            backend=backend,
            channel_block=channel_block,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.relu(self.fc1(x)))
