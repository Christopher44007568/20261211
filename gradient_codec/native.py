"""Automatic build and ctypes binding for the optional C11 codec kernel."""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
from array import array
from pathlib import Path

HERE = Path(__file__).resolve().parent
NATIVE_DIR = HERE / "native"
SOURCE = NATIVE_DIR / "gradient_codec.c"
LIBRARY = NATIVE_DIR / "libgradient_codec.so"


def build_library() -> Path:
    """Build the shared library with the system C compiler."""
    NATIVE_DIR.mkdir(parents=True, exist_ok=True)
    compiler = os.environ.get("CC", "gcc")
    command = [
        compiler,
        "-O3",
        "-std=c11",
        "-fPIC",
        "-shared",
        "-Wall",
        "-Wextra",
        "-o",
        str(LIBRARY),
        str(SOURCE),
        "-lm",
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(
            f"failed to build {LIBRARY}:\n{result.stderr or result.stdout}"
        )
    return LIBRARY


def _load_library() -> ctypes.CDLL | None:
    if os.environ.get("GRADIENT_CODEC_NO_NATIVE") == "1":
        return None
    try:
        if not LIBRARY.exists() or SOURCE.stat().st_mtime > LIBRARY.stat().st_mtime:
            build_library()
        library = ctypes.CDLL(str(LIBRARY))
    except (OSError, RuntimeError):
        return None

    library.gcodec_encode.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
    ]
    library.gcodec_encode.restype = ctypes.c_int
    library.gcodec_decode.argtypes = [
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
    ]
    library.gcodec_decode.restype = ctypes.c_int
    library.gcodec_sanitize.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    library.gcodec_sanitize.restype = ctypes.c_int
    library.gcodec_feedback.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int,
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
    ]
    library.gcodec_feedback.restype = ctypes.c_int
    library.gcodec_sgd_update_offset.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int,
        ctypes.c_double,
    ]
    library.gcodec_sgd_update_offset.restype = ctypes.c_int
    library.gcodec_add_scaled_offset.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int,
        ctypes.c_double,
    ]
    library.gcodec_add_scaled_offset.restype = ctypes.c_int
    return library


NATIVE_LIBRARY = _load_library()
NATIVE_AVAILABLE = NATIVE_LIBRARY is not None


def native_encode(values: array[float] | list[float]) -> bytes:
    if NATIVE_LIBRARY is None:
        raise RuntimeError("native codec is unavailable")
    n = len(values)
    if isinstance(values, array) and values.typecode == "d":
        value_array = (ctypes.c_double * n).from_buffer(values)
    else:
        value_array = (ctypes.c_double * n)(*[float(value) for value in values])

    capacity = n * 10 + 4096
    output = (ctypes.c_uint8 * capacity)()
    written = ctypes.c_int(0)
    status = NATIVE_LIBRARY.gcodec_encode(
        value_array,
        n,
        32,
        32.0,  # Must match quant.OUTLIER_FACTOR.
        8,
        output,
        capacity,
        ctypes.byref(written),
    )
    if status != 0:
        raise RuntimeError(f"gcodec_encode failed with status {status}")
    return bytes(output[: written.value])


def native_decode(payload: bytes, length: int) -> array[float]:
    if NATIVE_LIBRARY is None:
        raise RuntimeError("native codec is unavailable")
    payload_buffer = (ctypes.c_uint8 * len(payload)).from_buffer_copy(payload)
    output = (ctypes.c_double * length)()
    status = NATIVE_LIBRARY.gcodec_decode(
        payload_buffer,
        len(payload),
        length,
        32,
        output,
    )
    if status != 0:
        raise RuntimeError(f"gcodec_decode failed with status {status}")
    return array("d", output)


def _double_pointer(values: array[float] | list[float]):
    if isinstance(values, array) and values.typecode == "d":
        return (ctypes.c_double * len(values)).from_buffer(values)
    return (ctypes.c_double * len(values))(*[float(value) for value in values])


def native_sanitize(values: array[float] | list[float]):
    if NATIVE_LIBRARY is None:
        raise RuntimeError("native codec is unavailable")
    n = len(values)
    source = _double_pointer(values)
    output = (ctypes.c_double * n)()
    nan_count = ctypes.c_int()
    positive_inf_count = ctypes.c_int()
    negative_inf_count = ctypes.c_int()
    replaced = ctypes.c_int()
    abs_max = ctypes.c_double()
    l2_norm = ctypes.c_double()
    status = NATIVE_LIBRARY.gcodec_sanitize(
        source,
        n,
        output,
        ctypes.byref(nan_count),
        ctypes.byref(positive_inf_count),
        ctypes.byref(negative_inf_count),
        ctypes.byref(replaced),
        ctypes.byref(abs_max),
        ctypes.byref(l2_norm),
    )
    if status != 0:
        raise RuntimeError(f"gcodec_sanitize failed with status {status}")
    report = {
        "nan_count": nan_count.value,
        "positive_inf_count": positive_inf_count.value,
        "negative_inf_count": negative_inf_count.value,
        "replacement_count": replaced.value,
        "abs_max": abs_max.value,
        "l2_norm": l2_norm.value,
    }
    return array("d", output), report


def native_feedback(
    raw: array[float],
    decoded: array[float],
    pending: array[float],
    ledger_bits: bytearray,
    tiny_threshold: float,
) -> tuple[int, int, int]:
    if NATIVE_LIBRARY is None:
        raise RuntimeError("native codec is unavailable")
    n = len(raw)
    raw_pointer = (ctypes.c_double * n).from_buffer(raw)
    decoded_pointer = (ctypes.c_double * n).from_buffer(decoded)
    pending_pointer = (ctypes.c_double * n).from_buffer(pending)
    ledger_pointer = (ctypes.c_uint8 * len(ledger_bits)).from_buffer(ledger_bits)
    subquantum = ctypes.c_int()
    tiny_observations = ctypes.c_int()
    marked = ctypes.c_int()
    status = NATIVE_LIBRARY.gcodec_feedback(
        raw_pointer,
        decoded_pointer,
        n,
        pending_pointer,
        ledger_pointer,
        len(ledger_bits),
        tiny_threshold,
        ctypes.byref(subquantum),
        ctypes.byref(tiny_observations),
        ctypes.byref(marked),
    )
    if status != 0:
        raise RuntimeError(f"gcodec_feedback failed with status {status}")
    return subquantum.value, tiny_observations.value, marked.value


def native_sgd_update_offset(
    parameters: array[float],
    offset: int,
    gradient: array[float],
    learning_rate: float,
) -> None:
    if NATIVE_LIBRARY is None:
        raise RuntimeError("native codec is unavailable")
    n = len(gradient)
    parameters_pointer = (ctypes.c_double * len(parameters)).from_buffer(parameters)
    gradient_pointer = (ctypes.c_double * n).from_buffer(gradient)
    status = NATIVE_LIBRARY.gcodec_sgd_update_offset(
        parameters_pointer,
        offset,
        gradient_pointer,
        n,
        learning_rate,
    )
    if status != 0:
        raise RuntimeError(f"gcodec_sgd_update_offset failed with status {status}")


def native_add_scaled_offset(
    parameters: array[float],
    offset: int,
    correction: array[float],
    scale: float,
) -> None:
    if NATIVE_LIBRARY is None:
        raise RuntimeError("native codec is unavailable")
    n = len(correction)
    parameters_pointer = (ctypes.c_double * len(parameters)).from_buffer(parameters)
    correction_pointer = (ctypes.c_double * n).from_buffer(correction)
    status = NATIVE_LIBRARY.gcodec_add_scaled_offset(
        parameters_pointer,
        offset,
        correction_pointer,
        n,
        scale,
    )
    if status != 0:
        raise RuntimeError(f"gcodec_add_scaled_offset failed with status {status}")
