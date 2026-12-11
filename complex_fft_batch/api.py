"""Public Python API for the isolated complex FFT batch kernel."""

from __future__ import annotations

import ctypes
from array import array
from collections.abc import Sequence
from typing import Any

from ._native import check_status, lib

try:  # NumPy is optional; the package and all acceptance checks work without it.
    import numpy as np
except Exception:  # pragma: no cover - environment without NumPy
    np = None  # type: ignore[assignment]


__all__ = [
    "BatchFFT",
    "batch_fft",
    "fft",
    "fft_batch",
    "dft_bin_indices",
    "fft_frequency_order",
]


def _sign_from_direction(direction: str | int | None, sign: int | None) -> int:
    if sign is not None:
        if sign not in (-1, 1):
            raise ValueError("sign must be -1 for the forward DFT or +1 for the opposite exponent")
        return sign
    if direction is None or direction == "forward":
        return -1
    if direction == "inverse":
        return 1
    if isinstance(direction, int) and direction in (-1, 1):
        return direction
    raise ValueError("direction must be 'forward' or 'inverse'")


def _pack_sequence(values: Sequence[Any]) -> array:
    packed = array("d")
    append = packed.append
    for value in values:
        complex_value = complex(value)
        append(complex_value.real)
        append(complex_value.imag)
    return packed


def _complex_list_from_interleaved(buffer: array, start: int, count: int) -> list[complex]:
    result: list[complex] = []
    end = start + 2 * count
    for index in range(start, end, 2):
        result.append(complex(buffer[index], buffer[index + 1]))
    return result


def _double_pointer(buffer: array) -> ctypes.POINTER(ctypes.c_double):
    address = buffer.buffer_info()[0]
    return ctypes.cast(address, ctypes.POINTER(ctypes.c_double))


def _is_numpy_array(value: Any) -> bool:
    return np is not None and isinstance(value, np.ndarray)


def _fft_numpy(data: Any, sign: int) -> Any:
    array_value = np.asarray(data)
    if array_value.ndim not in (1, 2):
        raise ValueError("NumPy FFT input must be a one- or two-dimensional complex array")

    converted = np.ascontiguousarray(array_value, dtype=np.complex128)
    if converted.ndim == 1:
        batch = 1
        length = converted.shape[0]
    else:
        batch, length = converted.shape

    output = np.empty(converted.shape, dtype=np.complex128)
    if converted.size == 0:
        return output

    input_pointer = converted.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    output_pointer = output.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    status = lib.cfb_transform_batch(
        input_pointer, output_pointer, batch, length, sign, None
    )
    check_status(status)
    return output


def _fft_python_single(data: Sequence[Any], sign: int) -> list[complex]:
    values = list(data)
    if not values:
        return []

    packed_input = _pack_sequence(values)
    packed_output = array("d", [0.0]) * (2 * len(values))
    input_pointer = _double_pointer(packed_input)
    output_pointer = _double_pointer(packed_output)
    status = lib.cfb_transform_batch(
        input_pointer, output_pointer, 1, len(values), sign, None
    )
    check_status(status)
    return _complex_list_from_interleaved(packed_output, 0, len(values))


def _fft_python_batch(data: Sequence[Any], sign: int) -> list[list[complex]]:
    rows = list(data)
    if not rows:
        return []

    packed_input = array("d")
    lengths: list[int] = []
    for row in rows:
        packed_row = _pack_sequence(row)
        packed_input.extend(packed_row)
        lengths.append(len(packed_row) // 2)

    if not lengths or sum(lengths) == 0:
        return [[] for _ in rows]

    total_complex = sum(lengths)
    packed_output = array("d", [0.0]) * (2 * total_complex)
    input_pointer = _double_pointer(packed_input)
    output_pointer = _double_pointer(packed_output)

    equal_length = all(length == lengths[0] for length in lengths)
    if equal_length:
        length = lengths[0]
        status = lib.cfb_transform_batch(
            input_pointer,
            output_pointer,
            len(rows),
            length,
            sign,
            None,
        )
        check_status(status)
        stride = 2 * length
        return [
            _complex_list_from_interleaved(packed_output, b * stride, length)
            for b in range(len(rows))
        ]

    offsets = [0]
    for length in lengths:
        offsets.append(offsets[-1] + length)
    offset_array = (ctypes.c_size_t * len(offsets))(*offsets)
    offset_pointer = ctypes.cast(offset_array, ctypes.POINTER(ctypes.c_size_t))
    status = lib.cfb_transform_segments(
        input_pointer,
        output_pointer,
        offset_pointer,
        len(rows),
        sign,
        None,
    )
    check_status(status)

    return [
        _complex_list_from_interleaved(
            packed_output, 2 * offsets[i], offsets[i + 1] - offsets[i]
        )
        for i in range(len(rows))
    ]


def _looks_like_batch(data: Any) -> bool:
    if _is_numpy_array(data):
        return data.ndim == 2
    if isinstance(data, (list, tuple)):
        if len(data) == 0:
            return False
        first = data[0]
        return (
            isinstance(first, (list, tuple, array, Sequence))
            or _is_numpy_array(first)
        )
    return False


def batch_fft(
    data: Any,
    *,
    direction: str | None = "forward",
    sign: int | None = None,
) -> Any:
    """
    Transform one complex sequence or a batch of independent sequences.

    Accepted Python forms are a list/tuple of complex numbers for one sequence
    or a list/tuple of sequences for batches.  Rows may have different
    lengths.  NumPy complex128 arrays with shape ``(N,)`` or ``(B, N)`` are
    also accepted and return the same NumPy dtype and shape family.

    The DFT convention is X[k] = sum_n x[n] exp(-2*pi*i*k*n/N), with output
    bins in natural k = 0, 1, ..., N-1 order.  The input object is never
    modified.
    """
    resolved_sign = _sign_from_direction(direction, sign)

    if _is_numpy_array(data):
        return _fft_numpy(data, resolved_sign)
    if _looks_like_batch(data):
        return _fft_python_batch(data, resolved_sign)
    if isinstance(data, Sequence) and not isinstance(data, (str, bytes, bytearray)):
        return _fft_python_single(data, resolved_sign)
    raise TypeError(
        "batch_fft expects a complex sequence, a batch of sequences, or a NumPy complex array"
    )


def fft(data: Any, *, direction: str | None = "forward", sign: int | None = None) -> Any:
    """Single-sequence alias for :func:`batch_fft`."""
    return batch_fft(data, direction=direction, sign=sign)


def fft_batch(data: Any, *, direction: str | None = "forward", sign: int | None = None) -> Any:
    """Explicit batch alias for :func:`batch_fft`."""
    return batch_fft(data, direction=direction, sign=sign)


def dft_bin_indices(length: int) -> list[int]:
    """Return natural DFT bin identities ``0..length-1``."""
    if length < 0:
        raise ValueError("length must be non-negative")
    return list(range(length))


def fft_frequency_order(length: int, sample_rate: float = 1.0) -> list[float]:
    """
    Return physical frequencies in the same unsigned order as the kernel.

    Bin k has frequency ``k * sample_rate / N``.  This is not the shifted
    ``numpy.fft.fftfreq`` order; the kernel always returns natural DFT order.
    """
    if length < 0:
        raise ValueError("length must be non-negative")
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    if length == 0:
        return []
    step = float(sample_rate) / length
    return [k * step for k in range(length)]


class BatchFFT:
    """Small stateless convenience wrapper for repeated batch calls."""

    def __init__(self, *, direction: str = "forward", sign: int | None = None) -> None:
        self.direction = direction
        self.sign = _sign_from_direction(direction, sign)

    def transform(self, data: Any) -> Any:
        return batch_fft(data, sign=self.sign)

    __call__ = transform
