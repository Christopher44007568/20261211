"""Independent full-batch high-precision references used by acceptance tests."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment, linprog
from scipy.sparse import csr_matrix

from .cg import _build_equality_matrix


@dataclass
class ReferenceOutcome:
    plan: csr_matrix
    cost: float
    method: str
    row_ind: np.ndarray | None = None
    col_ind: np.ndarray | None = None


def reference_assignment(cost: np.ndarray) -> ReferenceOutcome:
    """Exact rectangular minimum-weight one-to-one assignment reference."""
    matrix = np.asarray(cost, dtype=np.float64)
    if matrix.ndim != 2 or not np.all(np.isfinite(matrix)):
        raise ValueError("assignment reference requires a finite 2-D cost matrix")
    row_ind, col_ind = linear_sum_assignment(matrix)
    plan = csr_matrix(
        (np.ones(row_ind.size, dtype=np.float64), (row_ind, col_ind)),
        shape=matrix.shape,
    )
    return ReferenceOutcome(
        plan=plan,
        cost=float(matrix[row_ind, col_ind].sum()),
        method="scipy.linear_sum_assignment",
        row_ind=row_ind,
        col_ind=col_ind,
    )


def full_batch_transport(
    cost: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    *,
    use_hungarian_for_unit_square: bool = True,
) -> ReferenceOutcome:
    """Solve the complete dense transportation LP with float64 HiGHS.

    This is the oracle for correctness and the "full pairwise connection"
    performance baseline.  It intentionally materializes every cost edge and
    every equality constraint variable.
    """
    matrix = np.asarray(cost, dtype=np.float64)
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError("cost must be two-dimensional")
    n, m = matrix.shape
    if a.shape != (n,) or b.shape != (m,):
        raise ValueError("marginal shapes must match cost dimensions")

    unit_square = (
        use_hungarian_for_unit_square
        and n == m
        and np.allclose(a, 1.0, rtol=0.0, atol=1e-14)
        and np.allclose(b, 1.0, rtol=0.0, atol=1e-14)
    )
    if unit_square:
        return reference_assignment(matrix)

    edge_count = n * m
    ei = np.repeat(np.arange(n, dtype=np.int64), m)
    ej = np.tile(np.arange(m, dtype=np.int64), n)
    equality = _build_equality_matrix(ei, ej, n, m)

    result = linprog(
        matrix.reshape(-1),
        A_eq=equality,
        b_eq=np.concatenate((a, b)),
        bounds=(0.0, None),
        method="highs",
        options={"presolve": True},
    )
    if not result.success or result.x is None:
        raise RuntimeError(f"full-batch reference LP failed: {result.message}")

    plan = csr_matrix((result.x, (ei, ej)), shape=(n, m)).tocsr()
    return ReferenceOutcome(
        plan=plan,
        cost=float(result.fun),
        method="scipy.optimize.linprog-highs-float64",
    )
