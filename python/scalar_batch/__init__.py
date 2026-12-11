"""Python/ctypes binding for the deterministic C++ scalar batch kernel."""

from __future__ import annotations

import ctypes
import os
from array import array
from pathlib import Path
from typing import Optional, Sequence, Tuple, Union

__version__ = "1.0.0"

ORDER_ASCENDING = 0
ORDER_DESCENDING = 1

POINT_OK = 0
POINT_NON_FINITE_POINT = 1
POINT_NON_FINITE_COEFFICIENT = 2
POINT_NON_FINITE_RESULT = 4

_ORDER_ALIASES = {
    "ascending": ORDER_ASCENDING,
    "asc": ORDER_ASCENDING,
    "normal": ORDER_ASCENDING,
    "power_ascending": ORDER_ASCENDING,
    "升幂": ORDER_ASCENDING,
    "普通": ORDER_ASCENDING,
    "descending": ORDER_DESCENDING,
    "desc": ORDER_DESCENDING,
    "reverse": ORDER_DESCENDING,
    "reversed": ORDER_DESCENDING,
    "逆序": ORDER_DESCENDING,
    "降幂": ORDER_DESCENDING,
}


class ScalarBatchError(RuntimeError):
    """Raised when the C ABI rejects an argument."""


def default_library_path() -> Path:
    env_path = os.environ.get("SCALAR_BATCH_LIB")
    if env_path:
        return Path(env_path)

    repository_root = Path(__file__).resolve().parents[2]
    candidate = repository_root / "build" / "libscalar_batch.so"
    if candidate.exists():
        return candidate
    return candidate


def load_library(path: Optional[Union[str, Path]] = None) -> ctypes.CDLL:
    library_path = Path(path) if path is not None else default_library_path()
    try:
        library = ctypes.CDLL(str(library_path))
    except OSError as error:
        raise ScalarBatchError(
            f"cannot load scalar_batch library at {library_path}: {error}"
        ) from error

    double_pointer = ctypes.POINTER(ctypes.c_double)
    uchar_pointer = ctypes.POINTER(ctypes.c_ubyte)

    library.scalar_batch_evaluate_f64.argtypes = [
        double_pointer,
        ctypes.c_size_t,
        ctypes.c_int,
        double_pointer,
        ctypes.c_size_t,
        double_pointer,
        uchar_pointer,
    ]
    library.scalar_batch_evaluate_f64.restype = ctypes.c_int

    library.scalar_batch_evaluate_even_odd_f64.argtypes = [
        double_pointer,
        ctypes.c_size_t,
        double_pointer,
        ctypes.c_size_t,
        double_pointer,
        ctypes.c_size_t,
        double_pointer,
        uchar_pointer,
    ]
    library.scalar_batch_evaluate_even_odd_f64.restype = ctypes.c_int

    library.scalar_batch_status_name.argtypes = [ctypes.c_ubyte]
    library.scalar_batch_status_name.restype = ctypes.c_char_p
    return library


_LIBRARY: Optional[ctypes.CDLL] = None


def library() -> ctypes.CDLL:
    global _LIBRARY
    if _LIBRARY is None:
        _LIBRARY = load_library()
    return _LIBRARY


def coefficient_order_code(order: Union[int, str]) -> int:
    if isinstance(order, int):
        if order in (ORDER_ASCENDING, ORDER_DESCENDING):
            return order
        raise ScalarBatchError(f"unknown coefficient order code: {order}")

    normalized = str(order).strip().lower()
    try:
        return _ORDER_ALIASES[normalized]
    except KeyError as error:
        raise ScalarBatchError(
            "order must be 'ascending'/'普通系数排列' or "
            "'descending'/'逆序系数'"
        ) from error


def as_double_array(values: Sequence[float]) -> array:
    if isinstance(values, array) and values.typecode == "d":
        return values

    try:
        import numpy as np

        if isinstance(values, np.ndarray):
            return np.ascontiguousarray(values, dtype=np.float64)
    except ImportError:
        pass

    # array's list/tuple constructor converts numeric values in C and avoids
    # the per-element Python generator path.
    return array("d", values)


def double_pointer(values) -> ctypes.POINTER(ctypes.c_double):
    if isinstance(values, array):
        address = values.buffer_info()[0]
    else:
        # NumPy float64 arrays expose ctypes.data when they are contiguous.
        address = values.ctypes.data
    return ctypes.cast(address, ctypes.POINTER(ctypes.c_double))


def status_name(status: int) -> str:
    return library().scalar_batch_status_name(ctypes.c_ubyte(status)).decode()


def evaluate_polynomial(
    coefficients: Sequence[float],
    points: Sequence[float],
    order: Union[int, str] = ORDER_ASCENDING,
    return_status: bool = False,
    native_library: Optional[ctypes.CDLL] = None,
) -> Union[array, Tuple[array, list]]:
    """Evaluate one polynomial at all points.

    Ascending order uses coefficients[k] as x**k. Descending order uses
    coefficients[k] as x**(len(coefficients)-1-k).
    """
    native = native_library or library()
    coeff_array = as_double_array(coefficients)
    point_array = as_double_array(points)
    output_array = array("d", [0.0]) * len(point_array)
    status_array = (ctypes.c_ubyte * len(point_array))() if return_status else None

    rc = native.scalar_batch_evaluate_f64(
        double_pointer(coeff_array),
        len(coeff_array),
        coefficient_order_code(order),
        double_pointer(point_array),
        len(point_array),
        double_pointer(output_array),
        status_array,
    )
    if rc != 0:
        raise ScalarBatchError("scalar_batch_evaluate_f64 rejected the arguments")

    if return_status:
        return output_array, list(status_array)
    return output_array


def evaluate_even_odd(
    even_coefficients: Sequence[float],
    odd_coefficients: Sequence[float],
    points: Sequence[float],
    return_status: bool = False,
    native_library: Optional[ctypes.CDLL] = None,
) -> Union[array, Tuple[array, list]]:
    """Evaluate P(x)=E(x**2)+x*O(x**2) from separate parity segments."""
    native = native_library or library()
    even_array = as_double_array(even_coefficients)
    odd_array = as_double_array(odd_coefficients)
    point_array = as_double_array(points)
    output_array = array("d", [0.0]) * len(point_array)
    status_array = (ctypes.c_ubyte * len(point_array))() if return_status else None

    rc = native.scalar_batch_evaluate_even_odd_f64(
        double_pointer(even_array),
        len(even_array),
        double_pointer(odd_array),
        len(odd_array),
        double_pointer(point_array),
        len(point_array),
        double_pointer(output_array),
        status_array,
    )
    if rc != 0:
        raise ScalarBatchError(
            "scalar_batch_evaluate_even_odd_f64 rejected the arguments"
        )

    if return_status:
        return output_array, list(status_array)
    return output_array


# Convenience aliases for callers that use a generic batch-evaluation name.
batch_evaluate = evaluate_polynomial
evaluate_scalar_function = evaluate_polynomial
evaluate_batch = evaluate_polynomial
