"""Optional ctypes binding for the fused 2x2 block kernel."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Optional

import numpy as np

from ._runtime import ensure_numpy_path

ensure_numpy_path()


_KERNEL_NAME = "block_update_2x2"


def candidate_library_paths() -> list[Path]:
    here = Path(__file__).resolve().parent
    root = here.parent
    paths = [
        Path(os.environ.get("BLOCKPRECOND_NATIVE_LIB", "")),
        here / "native" / "libblockprecond.so",
        root / "build" / "libblockprecond.so",
    ]
    return [path for path in paths if str(path) and str(path) != "." and path.exists()]


def load_kernel() -> Optional[ctypes.CDLL]:
    for path in candidate_library_paths():
        try:
            library = ctypes.CDLL(str(path))
            function = getattr(library, _KERNEL_NAME)
            pointer = ctypes.POINTER(ctypes.c_double)
            function.argtypes = [
                pointer,
                pointer,
                pointer,
                ctypes.c_double,
                ctypes.c_int,
                pointer,
            ]
            function.restype = ctypes.c_int
            return library
        except OSError:
            continue
    return None


KERNEL = load_kernel()


def kernel_available() -> bool:
    return KERNEL is not None


def _double_pointer(array: np.ndarray) -> ctypes.Array:
    if array.dtype != np.float64 or not array.flags.c_contiguous:
        raise ValueError("kernel arrays must be contiguous float64 arrays")
    return array.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def block_update_2x2(
    packed: np.ndarray,
    gradient: np.ndarray,
    parameter: np.ndarray,
    alpha: float,
    direction: Optional[np.ndarray] = None,
) -> None:
    """Apply one fused 2x2 block update in place."""
    if KERNEL is None:
        raise RuntimeError("native block kernel is not built")

    packed = np.ascontiguousarray(packed, dtype=np.float64)
    gradient = np.ascontiguousarray(gradient, dtype=np.float64)
    parameter = np.ascontiguousarray(parameter, dtype=np.float64)
    block_count = packed.shape[0]
    if packed.shape != (block_count, 3):
        raise ValueError("packed must have shape (block_count, 3)")
    if gradient.shape != (2 * block_count,) or parameter.shape != (2 * block_count,):
        raise ValueError("gradient and parameter must contain two coordinates per block")

    direction_pointer = None
    if direction is not None:
        direction = np.ascontiguousarray(direction, dtype=np.float64)
        if direction.shape != (2 * block_count,):
            raise ValueError("direction has the wrong shape")
        direction_pointer = _double_pointer(direction)

    return_code = KERNEL.block_update_2x2(
        _double_pointer(packed),
        _double_pointer(gradient),
        _double_pointer(parameter),
        float(alpha),
        int(block_count),
        direction_pointer,
    )
    if return_code != 0:
        if return_code == 1:
            raise ValueError("invalid kernel arguments")
        raise np.linalg.LinAlgError(
            f"block {return_code - 2} is not positive definite or contains a non-finite value"
        )
