"""High-level deterministic allocation API."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
from scipy.sparse import csr_matrix

from .cg import sharded_transport
from .costs import ArrayCostProvider, CostProvider, MaskedFeatureCost, ReorderedCostProvider
from .gradients import masked_feature_gradients


@dataclass
class AllocationResult:
    """Sparse allocation matrix plus accounting and endpoint gradients."""

    plan: csr_matrix
    cost: float
    row_totals: np.ndarray
    col_totals: np.ndarray
    grad_x: np.ndarray | None = None
    grad_y: np.ndarray | None = None
    edges: np.ndarray = field(default_factory=lambda: np.empty((0, 3)))
    rounds: int = 0
    candidate_edges: int = 0
    min_reduced_cost: float = 0.0
    converged: bool = True
    normalized_marginals: bool = True
    canonical_order_a: np.ndarray | None = None
    canonical_order_b: np.ndarray | None = None
    history: list[dict[str, float | int]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def dense(self) -> np.ndarray:
        """Return the dense ``N x M`` allocation matrix."""
        return self.plan.toarray()

    def edge_table(self, min_weight: float = 0.0) -> np.ndarray:
        """Return rows ``[source_index, target_index, allocation_weight]``."""
        coo = self.plan.tocoo()
        keep = coo.data > min_weight
        return np.column_stack(
            (coo.row[keep].astype(np.int64), coo.col[keep].astype(np.int64), coo.data[keep])
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "cost": self.cost,
            "row_totals": self.row_totals.tolist(),
            "col_totals": self.col_totals.tolist(),
            "grad_x": None if self.grad_x is None else self.grad_x.tolist(),
            "grad_y": None if self.grad_y is None else self.grad_y.tolist(),
            "edges": self.edge_table().tolist(),
            "rounds": self.rounds,
            "candidate_edges": self.candidate_edges,
            "min_reduced_cost": self.min_reduced_cost,
            "converged": self.converged,
            "normalized_marginals": self.normalized_marginals,
            "canonical_order_a": None if self.canonical_order_a is None else self.canonical_order_a.tolist(),
            "canonical_order_b": None if self.canonical_order_b is None else self.canonical_order_b.tolist(),
            "history": self.history,
            "metadata": self.metadata,
        }


def _prepare_marginals(
    n: int,
    m: int,
    weights_a: Sequence[float] | np.ndarray | None,
    weights_b: Sequence[float] | np.ndarray | None,
    normalize_marginals: bool,
) -> tuple[np.ndarray, np.ndarray]:
    if weights_a is None:
        a = np.full(n, 1.0 / n, dtype=np.float64)
    else:
        a = np.asarray(weights_a, dtype=np.float64)
    if weights_b is None:
        b = np.full(m, 1.0 / m, dtype=np.float64)
    else:
        b = np.asarray(weights_b, dtype=np.float64)

    if a.shape != (n,) or b.shape != (m,):
        raise ValueError("weights_a and weights_b must have one weight per sample")
    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        raise ValueError("weights must be finite")
    if np.any(a < 0.0) or np.any(b < 0.0):
        raise ValueError("weights must be nonnegative")

    if normalize_marginals:
        total_a = float(a.sum())
        total_b = float(b.sum())
        if total_a <= 0.0 or total_b <= 0.0:
            raise ValueError("each side must have positive total weight")
        a = a / total_a
        b = b / total_b
    else:
        total_a = float(a.sum())
        total_b = float(b.sum())
        if abs(total_a - total_b) > 1e-10 * max(1.0, total_a, total_b):
            raise ValueError("unnormalized marginals must have equal total mass")
    return a, b


def _id_order(ids: Sequence[Any]) -> np.ndarray:
    return np.asarray(sorted(range(len(ids)), key=lambda i: str(ids[i])), dtype=np.int64)


def _feature_order(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    keys: list[bytes] = []
    for i in range(x.shape[0]):
        row = np.array(x[i], dtype=np.float64, copy=True)
        observed = np.asarray(mask[i], dtype=bool)
        row[~observed] = 0.0
        row[row == 0.0] = 0.0
        keys.append(row.tobytes() + observed.astype(np.uint8).tobytes())
    return np.asarray(sorted(range(x.shape[0]), key=keys.__getitem__), dtype=np.int64)


def _cost_row_order(cost: np.ndarray) -> np.ndarray:
    keys = [cost[i].tobytes() for i in range(cost.shape[0])]
    return np.asarray(sorted(range(cost.shape[0]), key=keys.__getitem__), dtype=np.int64)


def _cost_column_order(cost: np.ndarray) -> np.ndarray:
    keys = [cost[:, j].tobytes() for j in range(cost.shape[1])]
    return np.asarray(sorted(range(cost.shape[1]), key=keys.__getitem__), dtype=np.int64)


def allocate(
    x: np.ndarray | Sequence[Sequence[float]] | None = None,
    y: np.ndarray | Sequence[Sequence[float]] | None = None,
    *,
    cost: np.ndarray | Sequence[Sequence[float]] | None = None,
    provider: CostProvider | None = None,
    mask_x: np.ndarray | Sequence[bool] | None = None,
    mask_y: np.ndarray | Sequence[bool] | None = None,
    weights_a: Sequence[float] | np.ndarray | None = None,
    weights_b: Sequence[float] | np.ndarray | None = None,
    ids_a: Sequence[Any] | None = None,
    ids_b: Sequence[Any] | None = None,
    normalize_marginals: bool = True,
    canonicalize: bool = True,
    return_gradients: bool | None = None,
    normalize_common_cost: bool = True,
    no_overlap_cost: float = 1.0,
    block_rows: int = 128,
    k_neighbors: int = 32,
    max_rounds: int = 30,
    add_budget: int | None = 2048,
    cert_tol_ratio: float = 1e-10,
) -> AllocationResult:
    """Compute a deterministic sharded optimal transport allocation.

    Parameters
    ----------
    x, y:
        Feature matrices with shapes ``(N, D)`` and ``(M, D)``.  Missing
        entries may be ``NaN`` or supplied through boolean masks.
    cost:
        Optional complete pairwise cost matrix.  It is used directly as a
        streaming provider; the solver does not create another full matrix.
    provider:
        Custom :class:`CostProvider` for block-computed or remote costs.
    weights_a, weights_b:
        Per-sample masses.  By default each side is normalized to total mass
        one, so unequal sample counts are represented as probability
        marginals ``1/N`` and ``1/M``.
    canonicalize:
        Sort samples by stable IDs or deterministic content keys before
        solving.  Mapping the result back makes arbitrary input permutations
        preserve the same sample-to-sample semantics.
    """
    if provider is not None:
        if cost is not None or x is not None or y is not None:
            raise ValueError("pass only one of provider, cost, or x/y features")
        base_provider = provider
        feature_provider: MaskedFeatureCost | None = None
        cost_array = None
    elif cost is not None:
        if x is not None or y is not None:
            raise ValueError("pass either cost or x/y features, not both")
        cost_array = np.asarray(cost, dtype=np.float64)
        base_provider = ArrayCostProvider(cost_array)
        feature_provider = None
    elif x is not None and y is not None:
        feature_provider = MaskedFeatureCost(
            x,
            y,
            mask_x=mask_x,
            mask_y=mask_y,
            normalize_common=normalize_common_cost,
            no_overlap_cost=no_overlap_cost,
        )
        base_provider = feature_provider
        cost_array = None
    else:
        raise ValueError("provide either x/y features, cost, or provider")

    n, m = base_provider.n, base_provider.m
    a_original, b_original = _prepare_marginals(
        n, m, weights_a, weights_b, normalize_marginals
    )

    canon_a = np.arange(n, dtype=np.int64)
    canon_b = np.arange(m, dtype=np.int64)
    if canonicalize:
        if ids_a is not None:
            if len(ids_a) != n:
                raise ValueError("ids_a length must match x/cost rows")
            canon_a = _id_order(ids_a)
        elif feature_provider is not None:
            canon_a = _feature_order(feature_provider.x, feature_provider.mask_x)
        elif cost_array is not None:
            canon_a = _cost_row_order(cost_array)

        if ids_b is not None:
            if len(ids_b) != m:
                raise ValueError("ids_b length must match x/cost columns")
            canon_b = _id_order(ids_b)
        elif feature_provider is not None:
            canon_b = _feature_order(feature_provider.y, feature_provider.mask_y)
        elif cost_array is not None:
            canon_b = _cost_column_order(cost_array)

    if np.array_equal(canon_a, np.arange(n)) and np.array_equal(canon_b, np.arange(m)):
        solver_provider = base_provider
    else:
        solver_provider = ReorderedCostProvider(base_provider, canon_a, canon_b)

    a_solver = a_original[canon_a]
    b_solver = b_original[canon_b]
    outcome = sharded_transport(
        solver_provider,
        a_solver,
        b_solver,
        block_rows=block_rows,
        k_neighbors=k_neighbors,
        max_rounds=max_rounds,
        add_budget=add_budget,
        cert_tol_ratio=cert_tol_ratio,
    )

    inv_a = np.argsort(canon_a)
    inv_b = np.argsort(canon_b)
    plan_original = outcome.plan[inv_a, :][:, inv_b].tocsr()
    plan_original.eliminate_zeros()

    grad_x = grad_y = None
    if return_gradients is None:
        return_gradients = feature_provider is not None
    if return_gradients and feature_provider is not None:
        canon_x = feature_provider.x_observed[canon_a]
        canon_y = feature_provider.y_observed[canon_b]
        grad_x_canon, grad_y_canon = masked_feature_gradients(
            outcome.plan,
            canon_x,
            canon_y,
            feature_provider.mask_x[canon_a],
            feature_provider.mask_y[canon_b],
            normalize_common=normalize_common_cost,
        )
        grad_x = grad_x_canon[inv_a]
        grad_y = grad_y_canon[inv_b]
    elif return_gradients and feature_provider is None:
        raise ValueError("endpoint gradients require x/y features or a feature cost provider")

    row_totals = np.asarray(plan_original.sum(axis=1), dtype=np.float64).ravel()
    col_totals = np.asarray(plan_original.sum(axis=0), dtype=np.float64).ravel()
    edges = np.column_stack(
        (
            plan_original.tocoo().row.astype(np.int64),
            plan_original.tocoo().col.astype(np.int64),
            plan_original.tocoo().data,
        )
    ) if plan_original.nnz else np.empty((0, 3))

    return AllocationResult(
        plan=plan_original,
        cost=float(outcome.cost),
        row_totals=row_totals,
        col_totals=col_totals,
        grad_x=grad_x,
        grad_y=grad_y,
        edges=edges,
        rounds=outcome.rounds,
        candidate_edges=outcome.candidate_edges,
        min_reduced_cost=outcome.min_reduced_cost,
        converged=outcome.converged,
        normalized_marginals=normalize_marginals,
        canonical_order_a=canon_a,
        canonical_order_b=canon_b,
        history=outcome.history,
        metadata={
            "block_rows": block_rows,
            "k_neighbors": k_neighbors,
            "add_budget": add_budget,
            "cost_backend": type(base_provider).__name__,
            "normalize_common_cost": normalize_common_cost,
        },
    )


def allocate_features(
    x: np.ndarray | Sequence[Sequence[float]],
    y: np.ndarray | Sequence[Sequence[float]],
    mask_x: np.ndarray | Sequence[bool] | None = None,
    mask_y: np.ndarray | Sequence[bool] | None = None,
    weights_a: Sequence[float] | np.ndarray | None = None,
    weights_b: Sequence[float] | np.ndarray | None = None,
    **kwargs: Any,
) -> AllocationResult:
    """Feature-matrix convenience wrapper for :func:`allocate`."""
    return allocate(
        x=x,
        y=y,
        mask_x=mask_x,
        mask_y=mask_y,
        weights_a=weights_a,
        weights_b=weights_b,
        **kwargs,
    )


def batch_allocate(
    pairs: Sequence[tuple[np.ndarray, np.ndarray] | dict[str, Any]],
    **kwargs: Any,
) -> list[AllocationResult]:
    """Allocate a sequence of independent ``(x, y)`` batches."""
    results: list[AllocationResult] = []
    for pair in pairs:
        if isinstance(pair, dict):
            results.append(allocate(**pair, **kwargs))
        else:
            x, y = pair
            results.append(allocate_features(x, y, **kwargs))
    return results
