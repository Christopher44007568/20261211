"""Optional ctypes binding for the exact C++ shard kernel.

The native library is an acceleration path only.  Every semantic rule lives in
the Python package and the C++ kernel mirrors the same exact-ID operations.
If the shared library is absent or cannot be loaded, callers use the pure
Python kernel.
"""

from __future__ import annotations

import ctypes
from array import array
from pathlib import Path
from typing import Optional

from .bags import BagShard
from .tables import SparseTable


PACKAGE_ROOT = Path(__file__).resolve().parent
LIBRARY_PATH = PACKAGE_ROOT / "native" / "libseb.so"


class SebUpdate(ctypes.Structure):
    _fields_ = [
        ("unique_count", ctypes.c_int32),
        ("dim", ctypes.c_int32),
        ("ids", ctypes.POINTER(ctypes.c_int64)),
        ("counts", ctypes.POINTER(ctypes.c_uint64)),
        ("table_rows", ctypes.POINTER(ctypes.c_int32)),
        ("gradients", ctypes.POINTER(ctypes.c_double)),
        ("outputs", ctypes.POINTER(ctypes.c_double)),
    ]


_library: Optional[ctypes.CDLL] = None
_load_failed = False


def load_library() -> Optional[ctypes.CDLL]:
    """Load and configure the native kernel once per process."""
    global _library, _load_failed
    if _library is not None:
        return _library
    if _load_failed or not LIBRARY_PATH.is_file():
        _load_failed = True
        return None

    try:
        library = ctypes.CDLL(str(LIBRARY_PATH))
        library.seb_process_shard.argtypes = [
            ctypes.c_void_p,  # ids
            ctypes.c_int64,   # position_count
            ctypes.c_void_p,  # offsets
            ctypes.c_int32,   # bag_count
            ctypes.c_void_p,  # coefficients
            ctypes.c_void_p,  # grad_output
            ctypes.c_int32,   # dim
            ctypes.c_void_p,  # table_ids
            ctypes.c_int32,   # table_size
            ctypes.c_void_p,  # table_slot_rows
            ctypes.c_int32,   # table_capacity
            ctypes.c_uint64,  # table_seed
            ctypes.c_void_p,  # parameters
            ctypes.c_int32,   # dtype_code
            ctypes.c_int64,   # missing_id
        ]
        library.seb_process_shard.restype = ctypes.POINTER(SebUpdate)
        library.seb_free_update.argtypes = [ctypes.POINTER(SebUpdate)]
        library.seb_free_update.restype = None
        library.seb_merge_updates.argtypes = [
            ctypes.c_void_p,  # global_rows
            ctypes.c_void_p,  # local_counts
            ctypes.c_void_p,  # local_gradients
            ctypes.c_int32,   # unique_count
            ctypes.c_int32,    # dim
            ctypes.c_int32,    # table_size
            ctypes.c_void_p,  # global_counts
            ctypes.c_void_p,  # global_gradients
        ]
        library.seb_merge_updates.restype = ctypes.c_int
    except (OSError, AttributeError):
        _load_failed = True
        return None

    _library = library
    return library


def native_available() -> bool:
    return load_library() is not None


def _array_from_pointer(pointer, byte_count: int, typecode: str) -> array:
    result = array(typecode)
    result.frombytes(ctypes.string_at(pointer, byte_count))
    return result


def process_shard_native(
    shard: BagShard,
    table: SparseTable,
) -> Optional[tuple[array, array, array, array, array]]:
    """Return compact ``(outputs, ids, counts, global_rows, gradients)``."""
    library = load_library()
    if library is None or table.slot_hasher is not None:
        return None

    data = shard.data
    dim = table.dim
    bag_count = data.num_bags
    position_count = len(data.ids)
    dtype_code = 0 if table.dtype == "f" else 1

    update_pointer = library.seb_process_shard(
        data.ids.buffer_info()[0],
        position_count,
        data.offsets.buffer_info()[0],
        bag_count,
        data.coefficients.buffer_info()[0],
        shard.grad_output.buffer_info()[0],
        dim,
        table.row_ids.buffer_info()[0],
        table.size,
        table.slot_rows.buffer_info()[0],
        table.capacity,
        table.seed,
        table.params.buffer_info()[0],
        dtype_code,
        data.missing_id,
    )
    if not update_pointer:
        raise RuntimeError("native sparse bag kernel rejected the shard")

    update = update_pointer.contents
    unique_count = int(update.unique_count)
    try:
        outputs = _array_from_pointer(
            update.outputs, bag_count * dim * 8, "d"
        )
        ids = _array_from_pointer(update.ids, unique_count * 8, "q")
        counts = _array_from_pointer(
            update.counts, unique_count * 8, "Q"
        )
        global_rows = _array_from_pointer(
            update.table_rows, unique_count * 4, "i"
        )
        gradients = _array_from_pointer(
            update.gradients, unique_count * dim * 8, "d"
        )
    finally:
        library.seb_free_update(update_pointer)

    return outputs, ids, counts, global_rows, gradients


def merge_native_updates(
    global_rows: array,
    counts: array,
    gradients: Optional[array],
    global_counts: array,
    global_gradients: Optional[array],
    dim: int,
    table_size: int,
) -> None:
    library = load_library()
    if library is None:
        raise RuntimeError("native kernel is unavailable")

    gradient_address = (
        gradients.buffer_info()[0] if gradients is not None else None
    )
    global_gradient_address = (
        global_gradients.buffer_info()[0]
        if global_gradients is not None
        else None
    )
    status = library.seb_merge_updates(
        global_rows.buffer_info()[0],
        counts.buffer_info()[0],
        gradient_address,
        len(global_rows),
        dim,
        table_size,
        global_counts.buffer_info()[0],
        global_gradient_address,
    )
    if status != 0:
        raise RuntimeError(f"native update merge failed with status {status}")
