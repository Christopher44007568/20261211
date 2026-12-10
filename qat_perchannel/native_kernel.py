"""ctypes binding for the optional fused CPU QAT kernel."""

from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Optional

import torch

from ._bootstrap import ensure_torch_importable

ensure_torch_importable()

_LIBRARY_PATH = Path(__file__).resolve().parent / "_native" / "libqat_qat_kernel.so"
_library: Optional[ctypes.CDLL] = None


class NativeKernelError(RuntimeError):
    pass


def library_path() -> Path:
    return _LIBRARY_PATH


def load_library() -> Optional[ctypes.CDLL]:
    global _library
    if _library is not None:
        return _library
    if not _LIBRARY_PATH.is_file():
        return None

    library = ctypes.CDLL(str(_LIBRARY_PATH))
    library.qat_kernel_version.restype = ctypes.c_char_p
    library.qat_kernel_openmp.restype = ctypes.c_int
    library.qat_kernel_threads.restype = ctypes.c_int
    library.qat_set_threads.argtypes = [ctypes.c_int]

    pointer = ctypes.c_void_p
    int64 = ctypes.c_int64
    int32 = ctypes.c_int

    library.qat_compute_scales_f32.argtypes = [
        pointer, int64, int64, pointer, int32
    ]
    library.qat_compute_scales_f32.restype = ctypes.c_int

    library.qat_quantize_f32.argtypes = [
        pointer, pointer, pointer, pointer,
        int64, int64, int32, int32, int64, int64,
    ]
    library.qat_quantize_f32.restype = ctypes.c_int

    library.qat_scale_backward_f32.argtypes = [
        pointer, pointer, pointer, int64, int64
    ]
    library.qat_scale_backward_f32.restype = ctypes.c_int

    _library = library
    return library


def is_available() -> bool:
    return load_library() is not None


def version() -> str:
    library = load_library()
    if library is None:
        return "unavailable"
    return library.qat_kernel_version().decode("utf-8")


def set_threads(threads: int) -> None:
    library = load_library()
    if library is not None:
        library.qat_set_threads(int(threads))


def compute_scales_f32(weight: torch.Tensor, scale: torch.Tensor, qmax: int) -> None:
    library = load_library()
    if library is None:
        raise NativeKernelError("native QAT kernel is not built")
    if weight.dtype != torch.float32 or scale.dtype != torch.float32:
        raise NativeKernelError("native scale kernel requires float32 tensors")
    weight_2d = weight.detach().contiguous().reshape(weight.shape[0], -1)
    channels, width = weight_2d.shape
    result = library.qat_compute_scales_f32(
        ctypes.c_void_p(weight_2d.data_ptr()),
        channels,
        width,
        ctypes.c_void_p(scale.data_ptr()),
        int(qmax),
    )
    if result != 0:
        raise NativeKernelError(f"qat_compute_scales_f32 failed with code {result}")


def quantize_f32(
    weight: torch.Tensor,
    scale: torch.Tensor,
    quantized: torch.Tensor,
    dequantized: torch.Tensor,
    qmin: int,
    qmax: int,
    channel_block: int,
    element_block: int,
) -> None:
    library = load_library()
    if library is None:
        raise NativeKernelError("native QAT kernel is not built")
    if weight.device.type != "cpu" or weight.dtype != torch.float32:
        raise NativeKernelError("native quantize kernel requires CPU float32 weight")
    if scale.device.type != "cpu" or scale.dtype != torch.float32:
        raise NativeKernelError("native quantize kernel requires CPU float32 scale")
    if quantized.dtype != torch.int8 or dequantized.dtype != torch.float32:
        raise NativeKernelError("native quantize kernel requires int8 codes and float32 output")
    if weight.dim() < 1 or scale.shape != (weight.shape[0],):
        raise NativeKernelError("native quantize kernel requires channel_dim=0 and a 1-D scale")

    weight_2d = weight.contiguous().reshape(weight.shape[0], -1)
    result = library.qat_quantize_f32(
        ctypes.c_void_p(weight_2d.data_ptr()),
        ctypes.c_void_p(scale.contiguous().data_ptr()),
        ctypes.c_void_p(quantized.data_ptr()),
        ctypes.c_void_p(dequantized.data_ptr()),
        weight_2d.shape[0],
        weight_2d.shape[1],
        int(qmin),
        int(qmax),
        int(channel_block),
        int(element_block),
    )
    if result != 0:
        raise NativeKernelError(f"qat_quantize_f32 failed with code {result}")


def scale_backward_f32(
    grad_dequantized: torch.Tensor,
    quantized: torch.Tensor,
    grad_scale: torch.Tensor,
) -> None:
    library = load_library()
    if library is None:
        raise NativeKernelError("native QAT kernel is not built")
    if grad_dequantized.device.type != "cpu" or grad_dequantized.dtype != torch.float32:
        raise NativeKernelError("native scale backward requires CPU float32 gradient")
    if quantized.dtype != torch.int8 or grad_scale.dtype != torch.float32:
        raise NativeKernelError("native scale backward requires int8 codes and float32 scale gradient")

    grad_2d = grad_dequantized.contiguous().reshape(grad_dequantized.shape[0], -1)
    q_2d = quantized.contiguous().reshape(quantized.shape[0], -1)
    result = library.qat_scale_backward_f32(
        ctypes.c_void_p(grad_2d.data_ptr()),
        ctypes.c_void_p(q_2d.data_ptr()),
        ctypes.c_void_p(grad_scale.data_ptr()),
        grad_2d.shape[0],
        grad_2d.shape[1],
    )
    if result != 0:
        raise NativeKernelError(f"qat_scale_backward_f32 failed with code {result}")
