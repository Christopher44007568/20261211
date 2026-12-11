#!/usr/bin/env python3
"""Independent high-precision reference for the deterministic LTS C-step core.

The production C++ implementation uses binary64 inputs and long double
accumulation. This reference converts the same Python floats (the same
binary64 values written as JSON) to ``decimal.Decimal`` and performs the same
fixed-order exhaustive seed/C-step procedure for small parity cases.

It is deliberately independent from the C++ source and uses only the Python
standard library.
"""

from __future__ import annotations

from decimal import Decimal, getcontext
from itertools import combinations
import math
from typing import Any

getcontext().prec = 70


def D(value: Any) -> Decimal:
    if isinstance(value, Decimal):
        return value
    if isinstance(value, float):
        # Decimal(float) preserves the exact binary64 value consumed by C++.
        return Decimal(value)
    return Decimal(str(value))


def solve_ols(rows: list[int], X: list[list[float]], y: list[float],
              d: int) -> list[Decimal] | None:
    """Solve the selected-row least-squares normal equations with Decimal LU."""
    n_rows = len(rows)
    gram = [[Decimal(0) for _ in range(d + 1)] for _ in range(d)]
    for row_index in rows:
        row = [D(X[row_index][j]) for j in range(d)]
        target = D(y[row_index])
        for j in range(d):
            for k in range(d):
                gram[j][k] += row[j] * row[k]
            gram[j][d] += row[j] * target

    scale = max(
        (abs(gram[i][j]) for i in range(d) for j in range(d)),
        default=Decimal(1),
    )
    tolerance = Decimal("1e-50") * max(Decimal(1), scale)

    for col in range(d):
        pivot = max(range(col, d), key=lambda r: abs(gram[r][col]))
        if abs(gram[pivot][col]) < tolerance:
            return None
        if pivot != col:
            gram[col], gram[pivot] = gram[pivot], gram[col]
        pivot_value = gram[col][col]
        for row in range(col + 1, d):
            factor = gram[row][col] / pivot_value
            gram[row][col] = Decimal(0)
            for j in range(col + 1, d + 1):
                gram[row][j] -= factor * gram[col][j]

    beta = [Decimal(0) for _ in range(d)]
    for row in range(d - 1, -1, -1):
        value = gram[row][d]
        for j in range(row + 1, d):
            value -= gram[row][j] * beta[j]
        beta[row] = value / gram[row][row]
    return beta


def residual_scores(beta: list[Decimal], X: list[list[float]],
                     y: list[float]) -> list[Decimal]:
    scores: list[Decimal] = []
    for i, target in enumerate(y):
        prediction = sum((D(X[i][j]) * beta[j] for j in range(len(beta))),
                         Decimal(0))
        residual = D(target) - prediction
        scores.append(residual * residual)
    return scores


def select_inliers(scores: list[Decimal], h: int) -> tuple[list[int], Decimal]:
    order = sorted(range(len(scores)), key=lambda i: (scores[i], i))
    selected_order = order[:h]
    objective = sum((scores[i] for i in selected_order), Decimal(0))
    return sorted(selected_order), objective


def refine(beta: list[Decimal], X: list[list[float]], y: list[float],
           h: int, max_rounds: int) -> tuple[list[Decimal], list[int], Decimal, int]:
    previous: list[int] | None = None
    rounds = 0
    current_inliers: list[int] = []
    objective = Decimal(0)

    for iteration in range(max_rounds):
        rounds = iteration + 1
        scores = residual_scores(beta, X, y)
        current_inliers, objective = select_inliers(scores, h)
        if iteration > 0 and current_inliers == previous:
            return beta, current_inliers, objective, rounds
        previous = current_inliers
        next_beta = solve_ols(current_inliers, X, y, len(beta))
        if next_beta is None:
            return beta, current_inliers, objective, rounds
        beta = next_beta

    scores = residual_scores(beta, X, y)
    current_inliers, objective = select_inliers(scores, h)
    return beta, current_inliers, objective, rounds


def solve_case(case: dict[str, Any], max_seed_rounds: int = 64,
               polish_rounds: int = 64) -> dict[str, Any]:
    X = case["X"]
    y = case["y"]
    n = len(y)
    d = len(X[0]) if X else int(case.get("d", 0))
    coverage = float(case.get("coverage_fraction", 0.5))
    coverage_decimal = Decimal(repr(coverage))
    h = int(math.ceil(float(coverage_decimal * Decimal(n) - Decimal("1e-12"))))
    if abs(coverage - 0.5) < 1e-12:
        h = (n + 1) // 2
    h = min(n, h)
    h = max(d, h)

    best: tuple[Decimal, list[int], tuple[Decimal, ...], int] | None = None
    seed_index = 0
    for seed in combinations(range(n), d):
        beta = solve_ols(list(seed), X, y, d)
        if beta is None:
            seed_index += 1
            continue
        beta, inliers, objective, _ = refine(
            beta, X, y, h, max_seed_rounds)
        candidate_key = (objective, inliers, tuple(beta), seed_index)
        if best is None or candidate_key[:3] < best[:3]:
            best = candidate_key
        seed_index += 1

    if best is None:
        raise RuntimeError("high-precision reference found no full-rank seed")

    _, inliers, beta_tuple, selected_seed = best
    beta = list(beta_tuple)
    beta, inliers, objective, _ = refine(beta, X, y, h, polish_rounds)
    scores = residual_scores(beta, X, y)
    inliers, objective = select_inliers(scores, h)

    return {
        "n": n,
        "d": d,
        "h": h,
        "coefficients": [float(value) for value in beta],
        "coefficients_decimal": [str(value) for value in beta],
        "inlier_indices": inliers,
        "objective": float(objective),
        "objective_decimal": str(objective),
        "selected_seed": selected_seed,
    }


if __name__ == "__main__":
    import json
    import sys

    if len(sys.argv) != 2:
        raise SystemExit("usage: high_precision_reference.py CASE.json")
    with open(sys.argv[1], encoding="utf-8") as handle:
        case = json.load(handle)
    print(json.dumps(solve_case(case), ensure_ascii=False, indent=2))
