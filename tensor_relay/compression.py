"""Optional fast zstd backend through the system shared library.

The project remains runnable with the standard-library zlib backend.  The zstd
wrapper uses ``ctypes`` and the known decoded section length, so it does not
require a Python package or network access.
"""

from __future__ import annotations

import ctypes
import threading


class ZstdError(RuntimeError):
    pass


class ZstdBackend:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        try:
            library = ctypes.CDLL("libzstd.so.1")
        except OSError:
            self.available = False
            self._library = None
            return

        library.ZSTD_compressBound.restype = ctypes.c_size_t
        library.ZSTD_compressBound.argtypes = [ctypes.c_size_t]
        library.ZSTD_compress.restype = ctypes.c_size_t
        library.ZSTD_compress.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
        ]
        library.ZSTD_decompress.restype = ctypes.c_size_t
        library.ZSTD_decompress.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_size_t,
        ]
        library.ZSTD_isError.restype = ctypes.c_uint
        library.ZSTD_isError.argtypes = [ctypes.c_size_t]
        library.ZSTD_getErrorName.restype = ctypes.c_char_p
        library.ZSTD_getErrorName.argtypes = [ctypes.c_size_t]

        self.available = True
        self._library = library

    def _check(self, result: int) -> None:
        if self._library.ZSTD_isError(result):
            name = self._library.ZSTD_getErrorName(result)
            message = name.decode("utf-8", errors="replace") if name else "unknown"
            raise ZstdError(message)

    def compress(self, data: bytes, level: int = 9) -> bytes:
        if not self.available:
            raise ZstdError("libzstd.so.1 is unavailable")
        source = bytes(data)
        capacity = self._library.ZSTD_compressBound(len(source))
        destination = ctypes.create_string_buffer(capacity)
        with self._lock:
            result = self._library.ZSTD_compress(
                destination,
                capacity,
                source,
                len(source),
                level,
            )
        self._check(result)
        return destination.raw[:result]

    def decompress(self, data: bytes, expected_size: int) -> bytes:
        if not self.available:
            raise ZstdError("libzstd.so.1 is unavailable")
        source = bytes(data)
        destination = ctypes.create_string_buffer(expected_size)
        with self._lock:
            result = self._library.ZSTD_decompress(
                destination,
                expected_size,
                source,
                len(source),
            )
        self._check(result)
        if result != expected_size:
            raise ZstdError(
                f"zstd decompressed {result} bytes, expected {expected_size}"
            )
        return destination.raw[:result]


ZSTD = ZstdBackend()


def zstd_available() -> bool:
    return ZSTD.available


def preferred_sparse_profile() -> str:
    return "sparse-zstd" if ZSTD.available else "sparse-zlib"
