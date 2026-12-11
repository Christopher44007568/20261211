"""ctypes binding for the optional C++17 DCGN kernel."""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
from array import array
from pathlib import Path
from typing import Sequence

from .errors import KernelError

ROOT = Path(__file__).resolve().parents[1]
LIBRARY_PATH = ROOT / "build" / "libdcgn.so"
BUILD_SCRIPT = ROOT / "tools" / "build_native.py"


def ensure_native_library() -> Path:
    override = os.environ.get("DCGN_LIB")
    if override:
        path = Path(override).expanduser()
        if not path.is_file():
            raise KernelError(f"DCGN_LIB does not point to a library: {path}")
        return path
    if LIBRARY_PATH.is_file():
        return LIBRARY_PATH
    if os.environ.get("DCGN_NO_BUILD") == "1":
        raise KernelError(
            "native library is missing and DCGN_NO_BUILD=1; use the pure-Python kernel"
        )
    result = subprocess.run(
        [sys.executable, str(BUILD_SCRIPT), "--quiet"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    if result.returncode != 0 or not LIBRARY_PATH.is_file():
        detail = (result.stderr or result.stdout or "unknown build error").strip()
        raise KernelError(f"failed to build DCGN native kernel: {detail}")
    return LIBRARY_PATH


def _address(values: array | None) -> int | None:
    if values is None:
        return None
    if not isinstance(values, array):
        raise TypeError("native kernel expects array.array buffers")
    return values.buffer_info()[0]


class NativeKernel:
    """Thin typed wrapper around ``build/libdcgn.so``."""

    def __init__(self, library_path: str | Path | None = None) -> None:
        path = Path(library_path) if library_path else ensure_native_library()
        try:
            self._lib = ctypes.CDLL(str(path))
        except OSError as exc:
            raise KernelError(f"cannot load native library {path}: {exc}") from exc
        self.path = path
        self._configure()

    def _configure(self) -> None:
        lib = self._lib
        lib.dcgn_core_version.restype = ctypes.c_char_p

        stats_args = [
            ctypes.c_void_p,  # x
            ctypes.c_int, ctypes.c_int, ctypes.c_int,  # N C S
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,  # starts ends G
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,  # counts means m2
            ctypes.c_int,  # threads
        ]
        lib.dcgn_local_welford_f64.argtypes = stats_args
        lib.dcgn_local_welford_f64.restype = ctypes.c_int

        apply_args = [
            ctypes.c_void_p,  # x
            ctypes.c_void_p,  # dout
            ctypes.c_void_p,  # y
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,  # N C S G
            ctypes.c_void_p,  # channel_group
            ctypes.c_void_p, ctypes.c_void_p,  # mean inv
            ctypes.c_void_p, ctypes.c_void_p,  # gamma beta
            ctypes.c_void_p, ctypes.c_void_p,  # dgamma dbeta
            ctypes.c_int,
        ]
        lib.dcgn_apply_affine_f64.argtypes = apply_args
        lib.dcgn_apply_affine_f64.restype = ctypes.c_int

        baseline_args = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,  # x dout y
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,  # N C S G
            ctypes.c_void_p, ctypes.c_void_p,  # starts ends
            ctypes.c_void_p, ctypes.c_void_p,  # gamma beta
            ctypes.c_void_p, ctypes.c_void_p,  # dgamma dbeta
            ctypes.c_double,
        ]
        lib.dcgn_baseline_per_group_f64.argtypes = baseline_args
        lib.dcgn_baseline_per_group_f64.restype = ctypes.c_int

    def version(self) -> str:
        return self._lib.dcgn_core_version().decode("ascii")

    @staticmethod
    def integer_buffer(values: Sequence[int]) -> array:
        return array("i", values)

    @staticmethod
    def long_long_buffer(values: Sequence[int]) -> array:
        return array("q", values)

    def local_welford(
        self,
        x: array,
        sample_count: int,
        channels: int,
        spatial_count: int,
        group_starts: array,
        group_ends: array,
        counts: array,
        means: array,
        m2: array,
        threads: int = 1,
    ) -> None:
        status = self._lib.dcgn_local_welford_f64(
            _address(x),
            sample_count,
            channels,
            spatial_count,
            _address(group_starts),
            _address(group_ends),
            len(group_starts),
            _address(counts),
            _address(means),
            _address(m2),
            threads,
        )
        if status != 0:
            raise KernelError(f"dcgn_local_welford_f64 failed with status {status}")

    def apply_affine(
        self,
        x: array,
        dout: array | None,
        y: array,
        sample_count: int,
        channels: int,
        spatial_count: int,
        group_count: int,
        channel_group: array,
        family_mean: array,
        family_inv_std: array,
        gamma: array,
        beta: array,
        dgamma: array | None,
        dbeta: array | None,
        threads: int = 1,
    ) -> None:
        status = self._lib.dcgn_apply_affine_f64(
            _address(x),
            _address(dout),
            _address(y),
            sample_count,
            channels,
            spatial_count,
            group_count,
            _address(channel_group),
            _address(family_mean),
            _address(family_inv_std),
            _address(gamma),
            _address(beta),
            _address(dgamma),
            _address(dbeta),
            threads,
        )
        if status != 0:
            raise KernelError(f"dcgn_apply_affine_f64 failed with status {status}")

    def baseline_per_group(
        self,
        x: array,
        dout: array | None,
        y: array,
        sample_count: int,
        channels: int,
        spatial_count: int,
        group_starts: array,
        group_ends: array,
        gamma: array,
        beta: array,
        dgamma: array | None,
        dbeta: array | None,
        epsilon: float,
    ) -> None:
        status = self._lib.dcgn_baseline_per_group_f64(
            _address(x),
            _address(dout),
            _address(y),
            sample_count,
            channels,
            spatial_count,
            len(group_starts),
            _address(group_starts),
            _address(group_ends),
            _address(gamma),
            _address(beta),
            _address(dgamma),
            _address(dbeta),
            epsilon,
        )
        if status != 0:
            raise KernelError(f"dcgn_baseline_per_group_f64 failed with status {status}")
