"""Numerical comparison helpers used by tests and the acceptance report."""

from __future__ import annotations

from typing import Any

import numpy as np


def as_float64_array(value: Any) -> np.ndarray:
    """Convert NumPy arrays, lists, and PyTorch tensors without importing torch."""

    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=np.float64)


def max_relative_error(reference: Any, candidate: Any) -> float:
    """Maximum elementwise relative error with a floor for exact zeros.

    The floor only affects elements whose reference is exactly zero.  A
    nonzero candidate at such a position produces a large error, so lossy
    codecs cannot hide gradient spikes behind a small denominator.
    """

    ref = as_float64_array(reference)
    got = as_float64_array(candidate)
    if ref.shape != got.shape:
        raise ValueError(f"shape mismatch: {ref.shape} != {got.shape}")

    denominator = np.maximum(np.abs(ref), 1e-300)
    return float(np.max(np.abs(got - ref) / denominator))


def scaled_max_absolute_error(reference: Any, candidate: Any) -> float:
    """Max absolute error normalized by the largest reference magnitude."""

    ref = as_float64_array(reference)
    got = as_float64_array(candidate)
    scale = max(float(np.max(np.abs(ref))), 1e-300)
    return float(np.max(np.abs(got - ref)) / scale)


def relative_l2_error(reference: Any, candidate: Any) -> float:
    ref = as_float64_array(reference).reshape(-1)
    got = as_float64_array(candidate).reshape(-1)
    reference_norm = float(np.linalg.norm(ref))
    if reference_norm <= 1e-300:
        return float(np.linalg.norm(got))
    return float(np.linalg.norm(got - ref) / reference_norm)


def compare_numeric(reference: Any, candidate: Any) -> dict[str, float]:
    return {
        "max_relative": max_relative_error(reference, candidate),
        "scaled_max_absolute": scaled_max_absolute_error(reference, candidate),
        "relative_l2": relative_l2_error(reference, candidate),
    }
