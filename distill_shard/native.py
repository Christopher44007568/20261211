"""Optional fused C++/std-thread backend loaded through ctypes."""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from .errors import DistillShardError


PACKAGE_DIR = Path(__file__).resolve().parent
NATIVE_DIR = PACKAGE_DIR / "native"
SOURCE_PATH = NATIVE_DIR / "kd_kernel.cpp"
LIBRARY_PATH = NATIVE_DIR / "kd_kernel.so"

_DOUBLE_PTR = ctypes.POINTER(ctypes.c_double)


class NativeKernelError(DistillShardError):
    pass


def build_native_library(*, force: bool = False, verbose: bool = False) -> Path:
    compiler = shutil.which("g++") or shutil.which("c++") or shutil.which("clang++")
    if compiler is None:
        raise NativeKernelError("No C++ compiler found; install g++ or use the NumPy backend")
    if not SOURCE_PATH.exists():
        raise NativeKernelError(f"native source missing: {SOURCE_PATH}")

    needs_build = force or not LIBRARY_PATH.exists()
    if not needs_build:
        try:
            needs_build = LIBRARY_PATH.stat().st_mtime_ns < SOURCE_PATH.stat().st_mtime_ns
        except OSError:
            needs_build = True
    if not needs_build:
        return LIBRARY_PATH

    command = [
        compiler,
        "-O3",
        "-std=c++17",
        "-pthread",
        "-shared",
        "-fPIC",
        "-march=native",
        str(SOURCE_PATH),
        "-o",
        str(LIBRARY_PATH),
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise NativeKernelError(
            f"native kernel build failed ({compiler}, exit {result.returncode}):\n"
            f"{result.stderr.strip() or result.stdout.strip()}"
        )
    if verbose:
        print(f"built {LIBRARY_PATH}")
    return LIBRARY_PATH


class NativeKDKernel:
    def __init__(self, library_path: Path | str = LIBRARY_PATH, *, build: bool = True):
        path = Path(library_path)
        if not path.exists() and build:
            path = build_native_library()
        if not path.exists():
            raise NativeKernelError(f"native library does not exist: {path}")
        try:
            self._library = ctypes.CDLL(str(path))
        except OSError as exc:
            raise NativeKernelError(f"cannot load native library {path}: {exc}") from exc

        self._library.kd_kernel_version.restype = ctypes.c_char_p
        self._library.kd_step.argtypes = [
            _DOUBLE_PTR, _DOUBLE_PTR, _DOUBLE_PTR, _DOUBLE_PTR, _DOUBLE_PTR, _DOUBLE_PTR,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double,
            _DOUBLE_PTR, _DOUBLE_PTR, _DOUBLE_PTR, ctypes.POINTER(ctypes.c_double),
            _DOUBLE_PTR, _DOUBLE_PTR, _DOUBLE_PTR, _DOUBLE_PTR, ctypes.c_int,
        ]
        self._library.kd_step.restype = ctypes.c_int
        self.version = self._library.kd_kernel_version().decode("utf-8")
        self.path = path

    @staticmethod
    def _pointer(array: np.ndarray) -> ctypes.Array[Any] | ctypes._Pointer[ctypes.c_double]:
        if not array.flags.c_contiguous or array.dtype != np.float64:
            raise ValueError("native kernel requires a contiguous float64 array")
        return array.ctypes.data_as(_DOUBLE_PTR)

    def step(
        self,
        x: np.ndarray,
        w1: np.ndarray,
        b1: np.ndarray,
        w2: np.ndarray,
        b2: np.ndarray,
        teacher_logits: np.ndarray,
        temperature: float,
        *,
        thread_count: int = 4,
        student_logits: np.ndarray | None = None,
        teacher_probs: np.ndarray | None = None,
        student_probs: np.ndarray | None = None,
    ) -> dict[str, Any]:
        x = np.ascontiguousarray(x, dtype=np.float64)
        w1 = np.ascontiguousarray(w1, dtype=np.float64)
        b1 = np.ascontiguousarray(b1, dtype=np.float64)
        w2 = np.ascontiguousarray(w2, dtype=np.float64)
        b2 = np.ascontiguousarray(b2, dtype=np.float64)
        teacher_logits = np.ascontiguousarray(teacher_logits, dtype=np.float64)

        n_samples, input_dim = x.shape
        hidden_dim = w1.shape[1]
        class_count = w2.shape[1]
        if w1.shape != (input_dim, hidden_dim) or w2.shape != (hidden_dim, class_count):
            raise ValueError("inconsistent student parameter shapes")
        if teacher_logits.shape != (n_samples, class_count):
            raise ValueError("teacher logits shape does not match student output")

        if student_logits is None:
            student_logits = np.empty((n_samples, class_count), dtype=np.float64)
        if teacher_probs is None:
            teacher_probs = np.empty((n_samples, class_count), dtype=np.float64)
        if student_probs is None:
            student_probs = np.empty((n_samples, class_count), dtype=np.float64)
        loss = ctypes.c_double(0.0)
        grad_w1 = np.empty_like(w1)
        grad_b1 = np.empty_like(b1)
        grad_w2 = np.empty_like(w2)
        grad_b2 = np.empty_like(b2)

        return_code = self._library.kd_step(
            self._pointer(x), self._pointer(w1), self._pointer(b1),
            self._pointer(w2), self._pointer(b2), self._pointer(teacher_logits),
            int(n_samples), int(input_dim), int(hidden_dim), int(class_count),
            ctypes.c_double(float(temperature)),
            self._pointer(student_logits), self._pointer(teacher_probs),
            self._pointer(student_probs), ctypes.byref(loss),
            self._pointer(grad_w1), self._pointer(grad_b1),
            self._pointer(grad_w2), self._pointer(grad_b2),
            int(thread_count),
        )
        if return_code != 0:
            raise NativeKernelError(f"kd_step failed with return code {return_code}")

        return {
            "loss": float(loss.value),
            "student_logits": student_logits,
            "teacher_probs": teacher_probs,
            "student_probs": student_probs,
            "gradients": {
                "w1": grad_w1,
                "b1": grad_b1,
                "w2": grad_w2,
                "b2": grad_b2,
            },
            "backend": f"native:{self.version}",
        }


def load_native_kernel(*, thread_count: int | None = None) -> NativeKDKernel | None:
    if os.environ.get("DISTILL_SHARD_DISABLE_NATIVE") == "1":
        return None
    try:
        return NativeKDKernel()
    except Exception:
        return None
