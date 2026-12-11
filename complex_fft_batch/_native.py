"""Load the small C++17 FFT kernel through its stable C ABI."""

from __future__ import annotations

import ctypes
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIBRARY_PATH = ROOT / "build" / "libcomplex_fft_batch.so"


class FFTRuntimeError(RuntimeError):
    """Raised when the native kernel rejects an argument or fails."""


_ERROR_MESSAGES = {
    -1: "invalid FFT kernel argument",
    -2: "FFT batch is too large for the native address space",
    -3: "FFT kernel allocation failed",
    -99: "unexpected FFT kernel failure",
}


def _build_library() -> Path:
    """Build the native library when a source checkout is used directly."""
    make = shutil.which("make")
    if make is not None:
        subprocess.run(
            [make, "-C", str(ROOT), "lib"],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
    else:
        compiler = shutil.which("g++") or shutil.which("c++")
        if compiler is None:
            raise FFTRuntimeError("a C++17 compiler is required to build the FFT kernel")
        LIBRARY_PATH.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                compiler,
                "-std=c++17",
                "-O3",
                "-Wall",
                "-Wextra",
                "-fPIC",
                "-shared",
                str(ROOT / "cpp" / "fft_batch.cpp"),
                "-o",
                str(LIBRARY_PATH),
            ],
            check=True,
        )
    return LIBRARY_PATH


def load_library() -> ctypes.CDLL:
    path = LIBRARY_PATH
    if not path.exists():
        path = _build_library()
    library = ctypes.CDLL(str(path))

    double_pointer = ctypes.POINTER(ctypes.c_double)
    size_pointer = ctypes.POINTER(ctypes.c_size_t)

    library.cfb_version.restype = ctypes.c_char_p

    library.cfb_transform_batch.argtypes = [
        double_pointer,
        double_pointer,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
    ]
    library.cfb_transform_batch.restype = ctypes.c_int

    library.cfb_transform_segments.argtypes = [
        double_pointer,
        double_pointer,
        size_pointer,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
    ]
    library.cfb_transform_segments.restype = ctypes.c_int

    library.cfb_naive_batch.argtypes = [
        double_pointer,
        double_pointer,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
    ]
    library.cfb_naive_batch.restype = ctypes.c_int

    library.cfb_estimated_scratch_bytes.argtypes = [ctypes.c_int32, ctypes.c_int32]
    library.cfb_estimated_scratch_bytes.restype = ctypes.c_size_t
    return library


lib = load_library()


def check_status(status: int) -> None:
    if status != 0:
        raise FFTRuntimeError(_ERROR_MESSAGES.get(status, f"native FFT error {status}"))


def version() -> str:
    return lib.cfb_version().decode("utf-8")
