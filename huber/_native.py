"""Low-level ctypes binding for the Huber one-dimensional C++ core."""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
import array
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence


class HuberError(RuntimeError):
    """Raised when the native core rejects an input or reports an error."""

    def __init__(self, status: int, message: str):
        super().__init__(f"Huber core failed with status {status}: {message}")
        self.status = status
        self.message = message


class HuberOptionsStruct(ctypes.Structure):
    _fields_ = [
        ("tuning", ctypes.c_double),
        ("confidence", ctypes.c_double),
        ("tolerance", ctypes.c_double),
        ("max_iterations", ctypes.c_int32),
        ("quantile_rule", ctypes.c_int32),
        ("reserved", ctypes.c_int32 * 4),
    ]


class HuberResultStruct(ctypes.Structure):
    _fields_ = [
        ("abi_version", ctypes.c_int32),
        ("status", ctypes.c_int32),
        ("input_count", ctypes.c_int64),
        ("positive_weight_count", ctypes.c_int64),
        ("unique_count", ctypes.c_int64),
        ("total_weight", ctypes.c_double),
        ("location", ctypes.c_double),
        ("scale", ctypes.c_double),
        ("mad_scale", ctypes.c_double),
        ("fallback_scale", ctypes.c_double),
        ("objective_sum", ctypes.c_double),
        ("objective_mean", ctypes.c_double),
        ("robust_se", ctypes.c_double),
        ("confidence_level", ctypes.c_double),
        ("interval_low", ctypes.c_double),
        ("interval_high", ctypes.c_double),
        ("center_quantile", ctypes.c_double),
        ("iterations", ctypes.c_int32),
        ("converged", ctypes.c_int32),
        ("zero_scale", ctypes.c_int32),
        ("used_fallback_scale", ctypes.c_int32),
        ("reserved", ctypes.c_int32 * 4),
        ("message", ctypes.c_char * 256),
    ]


@dataclass(frozen=True)
class NativeHuberResult:
    input_count: int
    positive_weight_count: int
    unique_count: int
    total_weight: float
    location: float
    scale: float
    mad_scale: float
    fallback_scale: float
    objective_sum: float
    objective_mean: float
    robust_se: float
    confidence_level: float
    interval_low: float
    interval_high: float
    center_quantile: float
    iterations: int
    converged: bool
    zero_scale: bool
    used_fallback_scale: bool
    message: str


def _library_path() -> Path:
    configured = os.environ.get("HUBER_ONE_LIB")
    if configured:
        return Path(configured).expanduser().resolve()
    return Path(__file__).resolve().parent.parent / "build" / "libhuber.so"


def load_library() -> ctypes.CDLL:
    path = _library_path()
    if not path.is_file():
        build_script = Path(__file__).resolve().parent.parent / "build.py"
        if build_script.is_file():
            completed = subprocess.run(
                [sys.executable, str(build_script)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            if completed.returncode != 0 or not path.is_file():
                detail = completed.stderr.strip() or completed.stdout.strip()
                raise HuberError(
                    4,
                    "failed to build native library: " + detail[-1200:],
                )
        if not path.is_file():
            raise HuberError(
                4,
                f"native library not found at {path}; run make build or bash build.sh",
            )
    library = ctypes.CDLL(str(path))

    library.huber_options_default.argtypes = [ctypes.POINTER(HuberOptionsStruct)]
    library.huber_options_default.restype = None

    library.huber_fit.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int64,
        ctypes.POINTER(HuberOptionsStruct),
        ctypes.POINTER(HuberResultStruct),
    ]
    library.huber_fit.restype = ctypes.c_int

    library.huber_fit_shards.argtypes = [
        ctypes.POINTER(ctypes.POINTER(ctypes.c_double)),
        ctypes.POINTER(ctypes.POINTER(ctypes.c_double)),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int32,
        ctypes.POINTER(HuberOptionsStruct),
        ctypes.POINTER(HuberResultStruct),
    ]
    library.huber_fit_shards.restype = ctypes.c_int
    library.huber_version.restype = ctypes.c_char_p
    return library


LIBRARY = load_library()


def _options(
    tuning: float,
    confidence: float,
    tolerance: float,
    max_iterations: int,
    quantile_rule: str,
) -> HuberOptionsStruct:
    options = HuberOptionsStruct()
    LIBRARY.huber_options_default(ctypes.byref(options))
    options.tuning = float(tuning)
    options.confidence = float(confidence)
    options.tolerance = float(tolerance)
    options.max_iterations = int(max_iterations)
    options.quantile_rule = 0 if quantile_rule == "boundary" else 1
    return options


def _double_buffer(values: Sequence[float]) -> tuple[array.array, ctypes.Array]:
    """Create a compact native double buffer without variadic ctypes copying."""
    if isinstance(values, array.array) and values.typecode == "d":
        buffer = values
    else:
        buffer = array.array("d", values)
    c_array = (ctypes.c_double * len(buffer)).from_buffer(buffer)
    return buffer, c_array


def _convert(result: HuberResultStruct) -> NativeHuberResult:
    return NativeHuberResult(
        input_count=int(result.input_count),
        positive_weight_count=int(result.positive_weight_count),
        unique_count=int(result.unique_count),
        total_weight=float(result.total_weight),
        location=float(result.location),
        scale=float(result.scale),
        mad_scale=float(result.mad_scale),
        fallback_scale=float(result.fallback_scale),
        objective_sum=float(result.objective_sum),
        objective_mean=float(result.objective_mean),
        robust_se=float(result.robust_se),
        confidence_level=float(result.confidence_level),
        interval_low=float(result.interval_low),
        interval_high=float(result.interval_high),
        center_quantile=float(result.center_quantile),
        iterations=int(result.iterations),
        converged=bool(result.converged),
        zero_scale=bool(result.zero_scale),
        used_fallback_scale=bool(result.used_fallback_scale),
        message=result.message.decode("utf-8", errors="replace"),
    )


def fit_native(
    values: Sequence[float],
    weights: Sequence[float] | None,
    tuning: float,
    confidence: float,
    tolerance: float,
    max_iterations: int,
    quantile_rule: str,
) -> NativeHuberResult:
    if weights is not None and len(weights) != len(values):
        raise ValueError("values and weights must have the same length")

    options = _options(
        tuning, confidence, tolerance, max_iterations, quantile_rule
    )
    result = HuberResultStruct()
    value_buffer, value_array = _double_buffer(values)
    weight_buffer = None
    weight_array = None
    if weights is not None:
        weight_buffer, weight_array = _double_buffer(weights)

    status = LIBRARY.huber_fit(
        value_array,
        weight_array,
        len(value_buffer),
        ctypes.byref(options),
        ctypes.byref(result),
    )
    if status != 0:
        raise HuberError(status, result.message.decode("utf-8", "replace"))
    return _convert(result)


def fit_shards_native(
    shards: Sequence[tuple[Sequence[float], Sequence[float] | None]],
    tuning: float,
    confidence: float,
    tolerance: float,
    max_iterations: int,
    quantile_rule: str,
) -> NativeHuberResult:
    normalized = list(shards)
    if not normalized:
        raise ValueError("at least one shard is required")

    options = _options(
        tuning, confidence, tolerance, max_iterations, quantile_rule
    )
    result = HuberResultStruct()

    value_buffers = []
    weight_buffers = []
    c_arrays = []
    value_pointers = (ctypes.POINTER(ctypes.c_double) * len(normalized))()
    weight_pointers = (ctypes.POINTER(ctypes.c_double) * len(normalized))()
    counts = (ctypes.c_int64 * len(normalized))()

    for index, (values, weights) in enumerate(normalized):
        if weights is not None and len(weights) != len(values):
            raise ValueError(f"shard {index} has mismatched values and weights")
        counts[index] = len(values)
        value_buffer, value_array = _double_buffer(values)
        value_buffers.append(value_buffer)
        c_arrays.append(value_array)
        value_pointers[index] = ctypes.cast(
            value_array, ctypes.POINTER(ctypes.c_double)
        )
        if weights is None:
            weight_pointers[index] = None
        else:
            weight_buffer, weight_array = _double_buffer(weights)
            weight_buffers.append(weight_buffer)
            c_arrays.append(weight_array)
            weight_pointers[index] = ctypes.cast(
                weight_array, ctypes.POINTER(ctypes.c_double)
            )

    status = LIBRARY.huber_fit_shards(
        value_pointers,
        weight_pointers,
        counts,
        len(normalized),
        ctypes.byref(options),
        ctypes.byref(result),
    )
    if status != 0:
        raise HuberError(status, result.message.decode("utf-8", "replace"))
    return _convert(result)


def native_version() -> str:
    return LIBRARY.huber_version().decode("utf-8")
