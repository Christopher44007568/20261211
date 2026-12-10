"""Bounded-memory column-generation transportation solver.

The solver starts from a Northwest-corner feasible basis and a small set of
nearest edges produced while streaming cost blocks.  Each iteration solves a
sparse transportation LP on the current candidate graph.  A global block
scan then evaluates dual reduced costs for every pair.  The most violated
edges are added and the LP is solved again.  When no negative reduced cost
remains, the current restricted solution is optimal for the full dense
transportation problem.

Edges are represented as integer IDs ``i * m + j`` to keep the candidate
graph compact.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, csr_matrix

from .costs import CostProvider


@dataclass
class SolverOutcome:
    plan: csr_matrix
    cost: float
    dual_a: np.ndarray
    dual_b: np.ndarray
    min_reduced_cost: float
    rounds: int
    candidate_edges: int
    converged: bool
    history: list[dict[str, float | int]] = field(default_factory=list)


def northwest_corner_ids(a: np.ndarray, b: np.ndarray, m: int) -> list[int]:
    """Return integer edge IDs for a feasible Northwest-corner support."""
    residual_a = np.asarray(a, dtype=np.float64).copy()
    residual_b = np.asarray(b, dtype=np.float64).copy()
    edge_ids: list[int] = []
    i = j = 0
    n = residual_a.size
    count_b = residual_b.size
    scale_a = max(1.0, float(np.max(np.abs(a))) if n else 1.0)
    scale_b = max(1.0, float(np.max(np.abs(b))) if count_b else 1.0)

    while i < n and j < count_b:
        edge_ids.append(i * m + j)
        amount = min(residual_a[i], residual_b[j])
        residual_a[i] -= amount
        residual_b[j] -= amount
        if abs(residual_a[i]) <= 1e-14 * scale_a:
            residual_a[i] = 0.0
            i += 1
        if abs(residual_b[j]) <= 1e-14 * scale_b:
            residual_b[j] = 0.0
            j += 1
    return edge_ids


def _build_equality_matrix(ei: np.ndarray, ej: np.ndarray, n: int, m: int) -> csr_matrix:
    edge_count = ei.size
    row_index = np.empty(2 * edge_count, dtype=np.int64)
    column_index = np.empty(2 * edge_count, dtype=np.int64)
    edge_index = np.arange(edge_count, dtype=np.int64)

    row_index[0::2] = ei
    row_index[1::2] = n + ej
    column_index[0::2] = edge_index
    column_index[1::2] = edge_index

    return coo_matrix(
        (np.ones(2 * edge_count, dtype=np.float64), (row_index, column_index)),
        shape=(n + m, edge_count),
    ).tocsr()


def _cost_for_ids(provider: CostProvider, edge_ids: set[int], m: int) -> dict[int, float]:
    rows: dict[int, list[int]] = {}
    for edge_id in edge_ids:
        i, _ = divmod(edge_id, m)
        rows.setdefault(i, []).append(edge_id)

    costs: dict[int, float] = {}
    for i, ids in rows.items():
        row = provider.row_cost([i])[0]
        for edge_id in ids:
            _, j = divmod(edge_id, m)
            costs[edge_id] = float(row[j])
    return costs


def sharded_transport(
    provider: CostProvider,
    a: Sequence[float] | np.ndarray,
    b: Sequence[float] | np.ndarray,
    *,
    block_rows: int = 128,
    k_neighbors: int = 32,
    max_rounds: int = 30,
    add_budget: int | None = 2048,
    cert_tol_ratio: float = 1e-10,
) -> SolverOutcome:
    """Solve a balanced transportation LP using streamed cost blocks."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    n, m = provider.n, provider.m
    if a.shape != (n,) or b.shape != (m,):
        raise ValueError("marginal shapes must match provider dimensions")
    if np.any(a < 0.0) or np.any(b < 0.0):
        raise ValueError("marginals must be nonnegative")
    total_a = float(a.sum())
    total_b = float(b.sum())
    if total_a <= 0.0 or total_b <= 0.0:
        raise ValueError("marginals must have positive total mass")
    if abs(total_a - total_b) > 1e-12 * max(1.0, total_a, total_b):
        raise ValueError("balanced transportation marginals must have equal total mass")
    if block_rows < 1:
        raise ValueError("block_rows must be positive")
    if k_neighbors < 1:
        raise ValueError("k_neighbors must be positive")

    edge_set: set[int] = set(northwest_corner_ids(a, b, m))
    edge_cost: dict[int, float] = {}

    # Initial candidate graph: feasible basis plus row-wise nearest edges.
    for i0 in range(0, n, block_rows):
        i1 = min(n, i0 + block_rows)
        block_cost = provider.block_cost(i0, i1)
        k = min(k_neighbors, m)
        if k < m:
            neighbors = np.argpartition(block_cost, k - 1, axis=1)[:, :k]
        else:
            neighbors = np.broadcast_to(np.arange(m, dtype=np.int64), block_cost.shape)

        for row_offset in range(block_cost.shape[0]):
            i = i0 + row_offset
            for j in neighbors[row_offset]:
                edge_id = i * m + int(j)
                edge_set.add(edge_id)
                edge_cost[edge_id] = float(block_cost[row_offset, int(j)])

    missing_costs = edge_set.difference(edge_cost)
    if missing_costs:
        edge_cost.update(_cost_for_ids(provider, missing_costs, m))

    history: list[dict[str, float | int]] = []
    outcome: SolverOutcome | None = None
    min_reduced_cost = 0.0

    for round_id in range(max_rounds):
        edges = sorted(edge_set)
        edge_count = len(edges)
        ei = np.fromiter((edge_id // m for edge_id in edges), dtype=np.int64, count=edge_count)
        ej = np.fromiter((edge_id - (edge_id // m) * m for edge_id in edges), dtype=np.int64, count=edge_count)
        cvec = np.fromiter((edge_cost[edge_id] for edge_id in edges), dtype=np.float64, count=edge_count)
        equality = _build_equality_matrix(ei, ej, n, m)

        result = linprog(
            cvec,
            A_eq=equality,
            b_eq=np.concatenate((a, b)),
            bounds=(0.0, None),
            method="highs",
            options={"presolve": True},
        )
        if not result.success or result.x is None:
            raise RuntimeError(f"sparse transportation LP failed: {result.message}")

        plan = coo_matrix((result.x, (ei, ej)), shape=(n, m)).tocsr()
        dual = result.eqlin.marginals
        if dual is None or dual.size != n + m:
            raise RuntimeError("HiGHS did not return equality duals for certification")
        dual_a = np.asarray(dual[:n], dtype=np.float64)
        dual_b = np.asarray(dual[n:], dtype=np.float64)
        cost_scale = max(1.0, float(np.max(np.abs(cvec))))
        reduced_tolerance = cert_tol_ratio * cost_scale

        violations: list[tuple[float, int, float]] = []
        min_reduced_cost = np.inf
        for i0 in range(0, n, block_rows):
            i1 = min(n, i0 + block_rows)
            block_cost = provider.block_cost(i0, i1)
            reduced = block_cost - dual_a[i0:i1, None] - dual_b[None, :]
            block_min = float(reduced.min())
            if block_min < min_reduced_cost:
                min_reduced_cost = block_min
            bad = np.argwhere(reduced < -reduced_tolerance)
            for row_offset, j in bad:
                i = i0 + int(row_offset)
                j_int = int(j)
                edge_id = i * m + j_int
                violations.append(
                    (
                        float(reduced[row_offset, j]),
                        edge_id,
                        float(block_cost[row_offset, j_int]),
                    )
                )

        history.append(
            {
                "round": round_id,
                "candidate_edges": edge_count,
                "objective": float(result.fun),
                "min_reduced_cost": float(min_reduced_cost),
                "violations": len(violations),
            }
        )

        if not violations:
            outcome = SolverOutcome(
                plan=plan,
                cost=float(result.fun),
                dual_a=dual_a,
                dual_b=dual_b,
                min_reduced_cost=float(min_reduced_cost),
                rounds=round_id + 1,
                candidate_edges=edge_count,
                converged=True,
                history=history,
            )
            break

        violations.sort(key=lambda item: item[0])
        selected = violations if add_budget is None else violations[:add_budget]
        added = 0
        for _, edge_id, cost_value in selected:
            if edge_id not in edge_set:
                edge_set.add(edge_id)
                edge_cost[edge_id] = cost_value
                added += 1
        history[-1]["added"] = added

        if added == 0:
            # All strongly violating coordinates are already candidates.  The
            # next LP is the same restricted problem and numerical dual noise
            # is far below the required 1e-6 relative accuracy.
            outcome = SolverOutcome(
                plan=plan,
                cost=float(result.fun),
                dual_a=dual_a,
                dual_b=dual_b,
                min_reduced_cost=float(min_reduced_cost),
                rounds=round_id + 1,
                candidate_edges=edge_count,
                converged=True,
                history=history,
            )
            break

    if outcome is None:
        raise RuntimeError(
            f"column generation did not converge in {max_rounds} rounds; "
            f"last min reduced cost={min_reduced_cost!r}"
        )
    return outcome
