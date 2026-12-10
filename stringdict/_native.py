"""ctypes binding and native library lifecycle."""

from __future__ import annotations

import ctypes
import subprocess
import sys
from array import array
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
LIBRARY_PATH = Path(__file__).resolve().with_name("libstringdict.so")
BUILD_SCRIPT = ROOT / "scripts" / "build_native.py"


class NativeLibraryError(RuntimeError):
    """Raised when the native core cannot be built or loaded."""


class StdStats(ctypes.Structure):
    _fields_ = [
        ("struct_bytes", ctypes.c_uint64),
        ("table_bytes", ctypes.c_uint64),
        ("record_bytes", ctypes.c_uint64),
        ("pool_capacity_bytes", ctypes.c_uint64),
        ("allocated_bytes", ctypes.c_uint64),
        ("pool_used", ctypes.c_uint64),
        ("table_capacity", ctypes.c_uint32),
        ("record_count", ctypes.c_uint32),
        ("record_capacity", ctypes.c_uint32),
        ("pool_capacity", ctypes.c_uint32),
        ("format_version", ctypes.c_uint32),
    ]


class StdIDList(ctypes.Structure):
    _fields_ = [
        ("ids", ctypes.POINTER(ctypes.c_uint32)),
        ("count", ctypes.c_size_t),
        ("capacity", ctypes.c_size_t),
        ("checksum", ctypes.c_uint64),
    ]


def build_library() -> Path:
    """Compile the C core when the shared library is absent or stale."""
    source = ROOT / "stringdict" / "native" / "stringdict.c"
    needs_build = not LIBRARY_PATH.exists()
    if not needs_build and source.exists() and source.stat().st_mtime > LIBRARY_PATH.stat().st_mtime:
        needs_build = True
    if not needs_build:
        return LIBRARY_PATH

    result = subprocess.run(
        [sys.executable, str(BUILD_SCRIPT)],
        text=True,
        capture_output=True,
        check=False,
    )
    if result.returncode != 0 or not LIBRARY_PATH.exists():
        details = (result.stdout or "") + (result.stderr or "")
        raise NativeLibraryError(f"Could not build stringdict native library:\n{details}")
    return LIBRARY_PATH


def load_library() -> ctypes.CDLL:
    try:
        path = build_library()
    except NativeLibraryError:
        if not LIBRARY_PATH.exists():
            raise
        # A checked-in or previously built binary remains usable when the
        # current shell lacks a compiler or the automatic rebuild is blocked.
        path = LIBRARY_PATH
    try:
        library = ctypes.CDLL(str(path))
    except OSError as exc:
        raise NativeLibraryError(f"Could not load {path}: {exc}") from exc

    library.stdict_last_error.restype = ctypes.c_int
    library.stdict_format_version.restype = ctypes.c_uint32

    library.stdict_new.argtypes = [ctypes.c_uint32]
    library.stdict_new.restype = ctypes.c_void_p
    library.stdict_free.argtypes = [ctypes.c_void_p]
    library.stdict_free.restype = None

    key_args = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    library.stdict_add.argtypes = key_args + [
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_int),
    ]
    library.stdict_add.restype = ctypes.c_int

    library.stdict_lookup.argtypes = key_args + [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    library.stdict_lookup.restype = ctypes.c_int

    library.stdict_delete.argtypes = key_args + [ctypes.POINTER(ctypes.c_int)]
    library.stdict_delete.restype = ctypes.c_int

    library.stdict_get_text.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    library.stdict_get_text.restype = ctypes.c_int

    library.stdict_encode_stream_into.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_uint8,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    library.stdict_encode_stream_into.restype = ctypes.c_int

    library.stdict_encode_stream_alloc.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_uint8,
        ctypes.c_int,
        ctypes.c_int,
    ]
    library.stdict_encode_stream_alloc.restype = ctypes.POINTER(StdIDList)

    library.stdict_id_list_free.argtypes = [ctypes.POINTER(StdIDList)]
    library.stdict_id_list_free.restype = None

    library.stdict_count_tokens.argtypes = [
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_uint8,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    library.stdict_count_tokens.restype = ctypes.c_int

    library.stdict_save.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    library.stdict_save.restype = ctypes.c_int
    library.stdict_load.argtypes = [ctypes.c_char_p]
    library.stdict_load.restype = ctypes.c_void_p

    library.stdict_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(StdStats)]
    library.stdict_stats.restype = ctypes.c_int
    library.stdict_record_count.argtypes = [ctypes.c_void_p]
    library.stdict_record_count.restype = ctypes.c_uint32
    return library


class IDBuffer:
    """Owned ``uint32`` ID sequence returned by the streaming encoder."""

    def __init__(self, library: ctypes.CDLL, pointer: ctypes.POINTER[StdIDList]) -> None:
        self._library = library
        self._pointer = pointer
        self._closed = False

    @property
    def count(self) -> int:
        return int(self._pointer.contents.count)

    @property
    def checksum(self) -> int:
        return int(self._pointer.contents.checksum)

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, index: int) -> int:
        count = self.count
        if index < 0:
            index += count
        if index < 0 or index >= count:
            raise IndexError("IDBuffer index out of range")
        return int(self._pointer.contents.ids[index])

    def __iter__(self):
        for index in range(self.count):
            yield self[index]

    def as_array(self) -> array:
        result = array("I", [0]) * self.count
        if self.count:
            ctypes.memmove(
                result.buffer_info()[0],
                self._pointer.contents.ids,
                self.count * ctypes.sizeof(ctypes.c_uint32),
            )
        return result

    def to_list(self) -> list[int]:
        return self.as_array().tolist()

    def close(self) -> None:
        if not self._closed and self._pointer:
            self._library.stdict_id_list_free(self._pointer)
            self._closed = True
            self._pointer = None  # type: ignore[assignment]

    def __enter__(self) -> "IDBuffer":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
