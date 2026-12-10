"""Small exact-to-high-precision incomplete-beta helpers.

The rank-selection mode uses integer beta parameters.  The continued fraction
is the standard Numerical Recipes evaluation, and the direct binomial checks
in the test suite cover the small-sample integer cases.
"""

from __future__ import annotations

import math


def _betacf(a: float, b: float, x: float) -> float:
    max_iterations = 300
    epsilon = 3.0e-15
    fp_min = 1.0e-300

    qab = a + b
    qap = a + 1.0
    qam = a - 1.0

    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fp_min:
        d = fp_min
    d = 1.0 / d
    h = d

    for iteration in range(1, max_iterations + 1):
        m2 = 2.0 * iteration
        aa = iteration * (b - iteration) * x / ((qam + m2) * (a + m2))

        d = 1.0 + aa * d
        if abs(d) < fp_min:
            d = fp_min
        c = 1.0 + aa / c
        if abs(c) < fp_min:
            c = fp_min
        d = 1.0 / d
        h *= d * c

        aa = -(a + iteration) * (qab + iteration) * x / (
            (a + m2) * (qap + m2)
        )
        d = 1.0 + aa * d
        if abs(d) < fp_min:
            d = fp_min
        c = 1.0 + aa / c
        if abs(c) < fp_min:
            c = fp_min
        d = 1.0 / d
        delta = d * c
        h *= delta

        if abs(delta - 1.0) < epsilon:
            break

    return h


def regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    """Return I_x(a, b), the regularized incomplete beta function."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    if a <= 0.0 or b <= 0.0:
        raise ValueError("beta parameters must be positive")

    log_beta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    prefix = math.exp(
        -log_beta + a * math.log(x) + b * math.log1p(-x)
    )

    if x < (a + 1.0) / (a + b + 2.0):
        value = prefix * _betacf(a, b, x) / a
    else:
        value = 1.0 - prefix * _betacf(b, a, 1.0 - x) / b

    return min(1.0, max(0.0, value))


def two_sided_rank_confidence(
    n: int, lower_rank: int, coverage: float
) -> float:
    """Confidence that [X_(r), X_(n-r+1)] has population content >= p.

    With r = lower_rank, the gap between the two order statistics has a
    Beta(n - 2r + 1, 2r) distribution.  Evaluating the complementary tail as
    I_(1-p)(2r, n-2r+1) is numerically stable for the rank search.
    """
    r = int(lower_rank)
    beta_a = 2 * r
    beta_b = n - 2 * r + 1
    if beta_b <= 0:
        return 0.0
    return regularized_incomplete_beta(beta_a, beta_b, 1.0 - float(coverage))


def one_sided_lower_rank_confidence(
    n: int, rank: int, coverage: float
) -> float:
    """Confidence that [X_(r), infinity) contains at least coverage p."""
    return regularized_incomplete_beta(
        int(rank), n - int(rank) + 1, 1.0 - float(coverage)
    )
