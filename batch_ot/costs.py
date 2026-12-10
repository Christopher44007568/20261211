"""Cost providers and missing-feature masked squared distances.

The default feature cost is the mean squared difference over coordinates
observed on both endpoints.  A coordinate missing on either side contributes
neither to the cost nor to an endpoint gradient.  Pairs with no jointly
observed coordinate receive an explicit finite ``no_overlap_cost``; they are
still part of the global allocation and are never silently removed.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np


class CostProvider:
    """Protocol for a streamable pairwise cost matrix."""

    n: int
    m: int

    def block_cost(self, i0: int, i1: int) -> np.ndarray:
        """Return costs for canonical rows ``[i0, i1)`` and all columns."""
        raise NotImplementedError

    def row_cost(self, row_indices: Sequence[int] | np.ndarray) -> np.ndarray:
        """Return costs for arbitrary canonical rows and all columns."""
        indices = np.asarray(row_indices, dtype=np.int64)
        blocks = [self.block_cost(int(i), int(i) + 1) for i in indices]
        return np.concatenate(blocks, axis=0) if blocks else np.empty((0, self.m))

    def cost_for_edges(self, edges: set[tuple[int, int]]) -> dict[tuple[int, int], float]:
        rows: dict[int, list[int]] = {}
        for i, j in edges:
            rows.setdefault(i, []).append(j)
        result: dict[tuple[int, int], float] = {}
        for i, columns in rows.items():
            row = self.row_cost([i])[0]
            for j in columns:
                result[(i, j)] = float(row[j])
        return result


class ArrayCostProvider(CostProvider):
    """Wrap an existing two-dimensional cost array without copying it."""

    def __init__(self, cost: np.ndarray | Sequence[Sequence[float]]):
        self.cost = np.asarray(cost, dtype=np.float64)
        if self.cost.ndim != 2:
            raise ValueError("cost must be a two-dimensional matrix")
        if not np.all(np.isfinite(self.cost)):
            raise ValueError("cost must contain only finite values")
        self.n, self.m = self.cost.shape

    def block_cost(self, i0: int, i1: int) -> np.ndarray:
        return self.cost[i0:i1]

    def row_cost(self, row_indices: Sequence[int] | np.ndarray) -> np.ndarray:
        return self.cost[np.asarray(row_indices, dtype=np.int64)]


class ReorderedCostProvider(CostProvider):
    """Present a provider under deterministic canonical row/column orders."""

    def __init__(
        self,
        base: CostProvider,
        row_order: Sequence[int] | np.ndarray,
        column_order: Sequence[int] | np.ndarray,
    ):
        self.base = base
        self.row_order = np.asarray(row_order, dtype=np.int64)
        self.column_order = np.asarray(column_order, dtype=np.int64)
        self.n = int(self.row_order.size)
        self.m = int(self.column_order.size)
        if self.row_order.size != base.n or self.column_order.size != base.m:
            raise ValueError("canonical permutations must preserve both dimensions")

    def block_cost(self, i0: int, i1: int) -> np.ndarray:
        original_rows = self.row_order[i0:i1]
        block = self.base.row_cost(original_rows)
        return block[:, self.column_order]

    def row_cost(self, row_indices: Sequence[int] | np.ndarray) -> np.ndarray:
        canonical_rows = np.asarray(row_indices, dtype=np.int64)
        original_rows = self.row_order[canonical_rows]
        block = self.base.row_cost(original_rows)
        return block[:, self.column_order]


def _as_feature_matrix(values: np.ndarray | Sequence[Sequence[float]], name: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError(f"{name} must have shape (n_samples, n_features)")
    return array


def normalize_mask(
    values: np.ndarray,
    mask: np.ndarray | Sequence[bool] | None,
    name: str,
) -> np.ndarray:
    if mask is None:
        mask_array = ~np.isnan(values)
    else:
        mask_array = np.asarray(mask, dtype=bool)
        if mask_array.shape != values.shape:
            raise ValueError(f"{name}_mask must have shape {values.shape}")

    observed = values[mask_array]
    if observed.size and not np.all(np.isfinite(observed)):
        raise ValueError(f"observed entries in {name} must be finite; use NaN for missing values")
    return mask_array


class MaskedFeatureCost(CostProvider):
    """Blocked masked squared-distance cost between two feature matrices."""

    def __init__(
        self,
        x: np.ndarray | Sequence[Sequence[float]],
        y: np.ndarray | Sequence[Sequence[float]],
        mask_x: np.ndarray | Sequence[bool] | None = None,
        mask_y: np.ndarray | Sequence[bool] | None = None,
        *,
        normalize_common: bool = True,
        no_overlap_cost: float = 1.0,
    ):
        self.x = _as_feature_matrix(x, "x")
        self.y = _as_feature_matrix(y, "y")
        if self.x.shape[1] != self.y.shape[1]:
            raise ValueError("x and y must have the same feature dimension")
        self.mask_x = normalize_mask(self.x, mask_x, "mask_x")
        self.mask_y = normalize_mask(self.y, mask_y, "mask_y")
        self.normalize_common = bool(normalize_common)
        self.no_overlap_cost = float(no_overlap_cost)
        if not np.isfinite(self.no_overlap_cost) or self.no_overlap_cost < 0:
            raise ValueError("no_overlap_cost must be a finite nonnegative number")

        # Missing entries are replaced by zero only after their masks are known.
        self.x_observed = np.where(self.mask_x, self.x, 0.0)
        self.y_observed = np.where(self.mask_y, self.y, 0.0)
        self.mask_x_float = self.mask_x.astype(np.float64)
        self.mask_y_float = self.mask_y.astype(np.float64)
        self.y_squared = self.y_observed * self.y_observed
        self.n, self.d = self.x.shape
        self.m = self.y.shape[0]

    def _cost_for_rows(
        self,
        x_block: np.ndarray,
        mask_x_block: np.ndarray,
    ) -> np.ndarray:
        # Common-coordinate count and the three expansion terms all use the
        # intersection mask.  Zero-filled missing coordinates must not enter
        # the squared-norm terms on the opposite endpoint.
        common_count = mask_x_block @ self.mask_y_float.T
        cost = x_block @ self.y_observed.T
        cost *= -2.0

        x_squared = x_block * x_block
        x_common_squared = x_squared @ self.mask_y_float.T
        cost += x_common_squared
        del x_squared, x_common_squared

        y_common_squared = mask_x_block @ self.y_squared.T
        cost += y_common_squared
        del y_common_squared

        np.maximum(cost, 0.0, out=cost)
        no_overlap = common_count == 0.0
        cost[no_overlap] = self.no_overlap_cost
        if self.normalize_common:
            np.maximum(common_count, 1.0, out=common_count)
            cost /= common_count
        return cost

    def block_cost(self, i0: int, i1: int) -> np.ndarray:
        if i0 < 0 or i1 > self.n or i0 > i1:
            raise IndexError("invalid row block")
        return self._cost_for_rows(
            self.x_observed[i0:i1],
            self.mask_x_float[i0:i1],
        )

    def row_cost(self, row_indices: Sequence[int] | np.ndarray) -> np.ndarray:
        indices = np.asarray(row_indices, dtype=np.int64)
        if indices.size == 0:
            return np.empty((0, self.m), dtype=np.float64)
        return self._cost_for_rows(
            self.x_observed[indices],
            self.mask_x_float[indices],
        )
