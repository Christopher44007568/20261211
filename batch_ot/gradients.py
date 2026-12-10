"""Analytic endpoint gradients for masked squared-distance OT costs."""

from __future__ import annotations

import numpy as np
from scipy.sparse import issparse


def masked_feature_gradients(
    plan: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    mask_x: np.ndarray | None = None,
    mask_y: np.ndarray | None = None,
    *,
    normalize_common: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``dL/dx`` and ``dL/dy`` for ``L = sum P_ij C_ij``.

    The transport plan is treated as the optimal envelope-theorem plan.  This
    is the exact gradient of the optimal transport value with respect to the
    endpoint features at a unique optimum and the standard subgradient at a
    tie.  Missing coordinates have zero derivative.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if mask_x is None:
        mask_x = ~np.isnan(x)
    if mask_y is None:
        mask_y = ~np.isnan(y)
    mask_x = np.asarray(mask_x, dtype=bool)
    mask_y = np.asarray(mask_y, dtype=bool)

    grad_x = np.zeros_like(x, dtype=np.float64)
    grad_y = np.zeros_like(y, dtype=np.float64)

    if issparse(plan):
        coo = plan.tocoo()
        rows = coo.row
        cols = coo.col
        weights = coo.data
    else:
        dense = np.asarray(plan, dtype=np.float64)
        rows, cols = np.nonzero(dense)
        weights = dense[rows, cols]

    for i, j, weight in zip(rows, cols, weights):
        weight = float(weight)
        if weight == 0.0:
            continue
        common = mask_x[int(i)] & mask_y[int(j)]
        common_count = int(common.sum())
        if common_count == 0:
            continue
        derivative_scale = 2.0 * weight
        if normalize_common:
            derivative_scale /= common_count
        difference = x[int(i)] - y[int(j)]
        contribution = derivative_scale * common * difference
        grad_x[int(i)] += contribution
        grad_y[int(j)] -= contribution

    return grad_x, grad_y
