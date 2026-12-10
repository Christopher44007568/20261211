"""Per-channel symmetric quantization and straight-through training gradients.

The canonical semantics are shared by the single-machine reference, the blocked
PyTorch backend, and the optional fused C++ backend.  All backends use the same
round-to-nearest-even rule and the same zero-scale convention.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch

from . import native_kernel


DEFAULT_BITS = 8
DEFAULT_CHANNEL_DIM = 0
DEFAULT_CHANNEL_BLOCK = 128
DEFAULT_ELEMENT_BLOCK = 256
EPSILON = 1e-12


@dataclass(frozen=True)
class QuantSpec:
    """Quantization contract.

    Symmetric signed quantization uses ``[-qmax, qmax]`` with an exact zero.
    For 8-bit weights this is ``[-127, 127]`` rather than the asymmetric
    ``[-128, 127]`` range, so zero remains representable without an offset.
    """

    bits: int = DEFAULT_BITS
    channel_dim: int = DEFAULT_CHANNEL_DIM
    qmin: Optional[int] = None
    qmax: Optional[int] = None
    rounding: str = "even"
    check_scale: bool = True

    def __post_init__(self) -> None:
        if not 2 <= self.bits <= 16:
            raise ValueError("bits must be in [2, 16] for this implementation")
        if self.rounding not in ("even", "half_away"):
            raise ValueError("rounding must be 'even' or 'half_away'")

        maximum = (1 << (self.bits - 1)) - 1
        qmax = maximum if self.qmax is None else int(self.qmax)
        qmin = -qmax if self.qmin is None else int(self.qmin)
        if qmin >= qmax or qmax > maximum or qmin < -(1 << (self.bits - 1)):
            raise ValueError(f"invalid integer quantization range [{qmin}, {qmax}]")

        object.__setattr__(self, "qmin", qmin)
        object.__setattr__(self, "qmax", qmax)

    @property
    def code_dtype(self) -> torch.dtype:
        if self.bits <= 8:
            return torch.int8
        if self.bits <= 16:
            return torch.int16
        return torch.int32


@dataclass
class QuantizationResult:
    quantized: torch.Tensor
    scale: torch.Tensor
    dequantized: torch.Tensor
    spec: QuantSpec
    backend: str


def normalize_channel_dim(channel_dim: int, ndim: int) -> int:
    if -ndim <= channel_dim < 0:
        return channel_dim + ndim
    if 0 <= channel_dim < ndim:
        return channel_dim
    raise ValueError(f"channel_dim={channel_dim} is outside tensor ndim={ndim}")


def reduction_dims(ndim: int, channel_dim: int) -> Tuple[int, ...]:
    channel_dim = normalize_channel_dim(channel_dim, ndim)
    return tuple(dim for dim in range(ndim) if dim != channel_dim)


def channel_count(weight: torch.Tensor, channel_dim: int) -> int:
    return int(weight.shape[normalize_channel_dim(channel_dim, weight.ndim)])


def compute_per_channel_scale(
    weight: torch.Tensor,
    spec: Optional[QuantSpec] = None,
    *,
    qmax: Optional[int] = None,
) -> torch.Tensor:
    """Return ``max(abs(w over non-channel axes)) / qmax``.

    An all-zero channel produces an exact zero scale.  No epsilon is inserted.
    """

    spec = spec or QuantSpec()
    qmax = spec.qmax if qmax is None else int(qmax)
    channel_dim = normalize_channel_dim(spec.channel_dim, weight.ndim)
    reduce_dims = reduction_dims(weight.ndim, channel_dim)

    max_abs = weight.detach().abs().amax(dim=reduce_dims)
    return max_abs / torch.tensor(float(qmax), dtype=weight.dtype, device=weight.device)


def _scale_broadcast_shape(weight: torch.Tensor, channel_dim: int) -> List[int]:
    channel_dim = normalize_channel_dim(channel_dim, weight.ndim)
    shape = [1] * weight.ndim
    shape[channel_dim] = weight.shape[channel_dim]
    return shape


def channel_axis_index(
    ndim: int, channel_dim: int, channel_slice: slice
) -> Tuple[slice, ...]:
    channel_dim = normalize_channel_dim(channel_dim, ndim)
    return (
        (slice(None),) * channel_dim
        + (channel_slice,)
        + (slice(None),) * (ndim - channel_dim - 1)
    )


def validate_scale(scale: torch.Tensor, channels: int, spec: QuantSpec) -> None:
    if scale.ndim != 1 or scale.shape[0] != channels:
        raise ValueError(
            f"scale must be a 1-D tensor of length {channels}, got shape {tuple(scale.shape)}"
        )
    if spec.check_scale:
        if not torch.isfinite(scale).all():
            bad = torch.nonzero(~torch.isfinite(scale), as_tuple=False).flatten().tolist()
            raise ValueError(f"non-finite per-channel scale at channels {bad[:10]}")
        if torch.any(scale < 0):
            bad = torch.nonzero(scale < 0, as_tuple=False).flatten().tolist()
            raise ValueError(f"per-channel scales must be nonnegative; bad channels {bad[:10]}")


def _round_to_integer(scaled: torch.Tensor, rounding: str) -> torch.Tensor:
    if rounding == "even":
        return torch.round(scaled)
    # Round half away from zero.  This is an explicit alternate contract and is
    # only used by tests that select it.
    return torch.sign(scaled) * torch.floor(torch.abs(scaled) + 0.5)


def _quantize_torch_full(
    weight: torch.Tensor,
    scale: torch.Tensor,
    spec: QuantSpec,
) -> Tuple[torch.Tensor, torch.Tensor]:
    channel_dim = normalize_channel_dim(spec.channel_dim, weight.ndim)
    scale_shape = _scale_broadcast_shape(weight, channel_dim)
    scale_broadcast = scale.reshape(scale_shape)

    # The replacement is only used for division.  The zero branch is selected
    # explicitly afterwards, so a zero scale never produces inf/NaN codes.
    safe_scale = torch.where(
        scale_broadcast > 0,
        scale_broadcast,
        torch.ones_like(scale_broadcast),
    )
    scaled = weight / safe_scale
    rounded = _round_to_integer(scaled, spec.rounding)
    clamped = torch.clamp(rounded, min=spec.qmin, max=spec.qmax)

    zero_scale = scale_broadcast == 0
    code_float = torch.where(zero_scale, torch.zeros_like(clamped), clamped)
    dequantized = code_float * scale_broadcast
    quantized = code_float.to(spec.code_dtype)
    return quantized, dequantized


def _quantize_torch_blocked(
    weight: torch.Tensor,
    scale: torch.Tensor,
    spec: QuantSpec,
    channel_block: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    channel_dim = normalize_channel_dim(spec.channel_dim, weight.ndim)
    channels = int(weight.shape[channel_dim])
    quantized = torch.empty_like(weight, dtype=spec.code_dtype)
    dequantized = torch.empty_like(weight)

    # This implementation currently tiles only the channel axis.  Slicing the
    # channel dimension keeps every scale index absolute and makes the final
    # odd block explicit.
    for begin in range(0, channels, channel_block):
        end = min(channels, begin + channel_block)
        channel_slice = slice(begin, end)
        axis_index = channel_axis_index(weight.ndim, channel_dim, channel_slice)
        weight_block = weight[axis_index]
        scale_block = scale[begin:end]
        q_block, deq_block = _quantize_torch_full(weight_block, scale_block, spec)

        quantized[axis_index] = q_block.to(spec.code_dtype)
        dequantized[axis_index] = deq_block

    return quantized, dequantized


def _can_use_native(
    weight: torch.Tensor,
    scale: torch.Tensor,
    spec: QuantSpec,
    backend: str,
) -> bool:
    if backend not in ("auto", "native") or spec.bits != DEFAULT_BITS or spec.rounding != "even":
        return False
    if weight.device.type != "cpu" or weight.dtype != torch.float32:
        return False
    if scale.device.type != "cpu" or scale.dtype != torch.float32:
        return False
    if normalize_channel_dim(spec.channel_dim, weight.ndim) != 0:
        return False
    return native_kernel.is_available()


def quantize_per_channel(
    weight: torch.Tensor,
    scale: Optional[torch.Tensor] = None,
    spec: Optional[QuantSpec] = None,
    *,
    backend: str = "auto",
    channel_block: int = DEFAULT_CHANNEL_BLOCK,
    element_block: int = DEFAULT_ELEMENT_BLOCK,
) -> QuantizationResult:
    """Quantize ``weight`` with one scale per channel.

    ``backend`` is ``"reference"`` for the straightforward full-tensor FP32
    PyTorch path, ``"blocked"`` for tiled PyTorch, or ``"native"``/``"auto"``
    for the fused C++ kernel when available.
    """

    spec = spec or QuantSpec()
    if backend not in ("auto", "reference", "blocked", "native"):
        raise ValueError("backend must be auto, reference, blocked, or native")
    if channel_block <= 0 or element_block <= 0:
        raise ValueError("block sizes must be positive")

    channels = channel_count(weight, spec.channel_dim)
    if scale is None:
        scale = compute_per_channel_scale(weight, spec)
    scale = scale.detach()
    validate_scale(scale, channels, spec)

    if backend == "native" or (backend == "auto" and _can_use_native(weight, scale, spec, backend)):
        if not _can_use_native(weight, scale, spec, "native"):
            if backend == "native":
                raise native_kernel.NativeKernelError(
                    "native backend requires CPU float32 channel-0 8-bit tensors and a built library"
                )
            quantized, dequantized = _quantize_torch_blocked(
                weight, scale, spec, channel_block
            )
            used_backend = "blocked-torch"
        else:
            quantized = torch.empty_like(weight, dtype=torch.int8)
            dequantized = torch.empty_like(weight, dtype=torch.float32)
            native_kernel.quantize_f32(
                weight,
                scale,
                quantized,
                dequantized,
                spec.qmin,
                spec.qmax,
                channel_block,
                element_block,
            )
            used_backend = native_kernel.version()
    elif backend == "reference":
        quantized, dequantized = _quantize_torch_full(weight, scale, spec)
        used_backend = "reference-torch"
    else:
        quantized, dequantized = _quantize_torch_blocked(
            weight, scale, spec, channel_block
        )
        used_backend = "blocked-torch"

    return QuantizationResult(
        quantized=quantized,
        scale=scale,
        dequantized=dequantized,
        spec=spec,
        backend=used_backend,
    )


def scale_gradient(
    grad_dequantized: torch.Tensor,
    quantized: torch.Tensor,
    scale: torch.Tensor,
    spec: QuantSpec,
    *,
    backend: str = "auto",
) -> torch.Tensor:
    """Compute the STE scale gradient ``sum(grad_deq * q)``."""

    channel_dim = normalize_channel_dim(spec.channel_dim, grad_dequantized.ndim)
    channels = int(scale.shape[0])
    if grad_dequantized.shape[channel_dim] != channels:
        raise ValueError("gradient channel count does not match scale")

    use_native = (
        backend in ("auto", "native")
        and spec.bits == DEFAULT_BITS
        and quantized.dtype == torch.int8
        and grad_dequantized.device.type == "cpu"
        and grad_dequantized.dtype == torch.float32
        and scale.dtype == torch.float32
        and channel_dim == 0
        and native_kernel.is_available()
    )
    if use_native:
        grad_scale = torch.empty_like(scale, dtype=torch.float32)
        native_kernel.scale_backward_f32(grad_dequantized, quantized, grad_scale)
        return grad_scale

    q_float = quantized.to(grad_dequantized.dtype)
    product = grad_dequantized * q_float
    return product.sum(dim=reduction_dims(grad_dequantized.ndim, channel_dim)).to(scale.dtype)


class PerChannelQuantizeFunction(torch.autograd.Function):
    """Custom STE node.

    Forward returns ``(dequantized, integer_codes)``.  The weight gradient is
    passed through unchanged, which is the straight-through estimator and never
    clips or removes small gradients.  The scale gradient uses the saved integer
    codes as fixed quantization-grid coordinates.
    """

    @staticmethod
    def forward(
        ctx,
        weight: torch.Tensor,
        scale: torch.Tensor,
        bits: int,
        qmin: int,
        qmax: int,
        channel_dim: int,
        rounding: str,
        backend: str,
        channel_block: int,
        element_block: int,
    ):
        spec = QuantSpec(
            bits=bits,
            channel_dim=channel_dim,
            qmin=qmin,
            qmax=qmax,
            rounding=rounding,
            check_scale=False,
        )
        result = quantize_per_channel(
            weight,
            scale,
            spec,
            backend=backend,
            channel_block=channel_block,
            element_block=element_block,
        )
        ctx.save_for_backward(result.quantized, scale)
        ctx.spec = spec
        ctx.backend = backend
        return result.dequantized, result.quantized

    @staticmethod
    def backward(ctx, grad_dequantized, grad_quantized):
        if grad_dequantized is None:
            return (None,) * 10

        quantized, scale = ctx.saved_tensors
        # STE for the master weight: no threshold, clamp, or magnitude filter.
        grad_weight = grad_dequantized
        grad_scale = scale_gradient(
            grad_dequantized,
            quantized,
            scale,
            ctx.spec,
            backend=ctx.backend,
        )
        return (
            grad_weight,
            grad_scale,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def qat_quantize(
    weight: torch.Tensor,
    scale: torch.Tensor,
    spec: Optional[QuantSpec] = None,
    *,
    backend: str = "auto",
    channel_block: int = DEFAULT_CHANNEL_BLOCK,
    element_block: int = DEFAULT_ELEMENT_BLOCK,
) -> QuantizationResult:
    """Differentiable QAT quantization entry point."""

    spec = spec or QuantSpec()
    channels = channel_count(weight, spec.channel_dim)
    validate_scale(scale, channels, spec)

    dequantized, quantized = PerChannelQuantizeFunction.apply(
        weight,
        scale,
        spec.bits,
        spec.qmin,
        spec.qmax,
        normalize_channel_dim(spec.channel_dim, weight.ndim),
        spec.rounding,
        backend,
        channel_block,
        element_block,
    )
    return QuantizationResult(
        quantized=quantized,
        scale=scale,
        dequantized=dequantized,
        spec=spec,
        backend="autograd-" + backend,
    )
