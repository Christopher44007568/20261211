"""Small numerical helpers shared by the optimizer and reference."""

from __future__ import annotations

import numpy as np


def l2_norm(values: np.ndarray) -> float:
    if values.size == 0:
        return 0.0
    return float(np.linalg.norm(values))


def stable_l2_norm(values: np.ndarray) -> float:
    """Compute an L2 norm without overflowing on large float64 values."""
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        return 0.0
    scale = float(np.max(np.abs(array)))
    if scale == 0.0:
        return 0.0
    if not np.isfinite(scale):
        return float("inf")
    scaled = array / scale
    return scale * float(np.sqrt(np.sum(scaled * scaled, dtype=np.float64)))


def max_abs_difference(left: np.ndarray, right: np.ndarray) -> float:
    left_array = np.asarray(left, dtype=np.float64)
    right_array = np.asarray(right, dtype=np.float64)
    if left_array.shape != right_array.shape:
        raise ValueError("arrays must have the same shape")
    if left_array.size == 0:
        return 0.0
    return float(np.max(np.abs(left_array - right_array)))


def relative_max_difference(left: np.ndarray, right: np.ndarray, epsilon: float = 1e-12) -> float:
    left_array = np.asarray(left, dtype=np.float64)
    right_array = np.asarray(right, dtype=np.float64)
    denominator = np.maximum(np.abs(right_array), epsilon)
    return float(np.max(np.abs(left_array - right_array) / denominator))
