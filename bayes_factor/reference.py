"""Independent high-precision reference used by differential acceptance.

This module intentionally uses mpmath when the optional scientific Python
user packages are available.  The production package itself does not import
mpmath or NumPy.
"""

from __future__ import annotations

import random
from decimal import Decimal
from typing import Any, Sequence


def mpmath_available() -> bool:
    try:
        import mpmath  # noqa: F401
    except ImportError:
        return False
    return True


def _mpmath():
    try:
        import mpmath as mp
    except ImportError as exc:  # pragma: no cover - environment dependency
        raise RuntimeError(
            "high-precision reference requires mpmath; install it or add the "
            "user site-packages to PYTHONPATH"
        ) from exc
    return mp


def reference_log_bayes_factor(
    counts: Sequence[int],
    prior_scale: Any = 1,
    *,
    dps: int = 180,
    prior_alpha: Any = None,
    prior_beta: Any = None,
) -> Any:
    """Compute the same Beta-Binomial LBF with arbitrary-precision mpmath."""

    mp = _mpmath()
    mp.mp.dps = dps
    a_s, a_f, b_s, b_f = (int(value) for value in counts)

    if prior_alpha is not None and prior_beta is not None:
        alpha = mp.mpf(str(prior_alpha))
        beta = mp.mpf(str(prior_beta))
    else:
        scale = mp.mpf(str(prior_scale))
        alpha = scale / 2
        beta = scale / 2

    def log_beta(x: Any, y: Any) -> Any:
        return mp.log(mp.beta(x, y))

    return (
        log_beta(a_s + alpha, a_f + beta)
        + log_beta(b_s + alpha, b_f + beta)
        - log_beta(a_s + b_s + alpha, a_f + b_f + beta)
        - log_beta(alpha, beta)
    )


def reference_beta_quantile(
    alpha: Any,
    beta: Any,
    probability: float,
    *,
    dps: int = 120,
) -> Any:
    """Equal-tail Beta quantile by high-precision bisection."""

    mp = _mpmath()
    mp.mp.dps = dps
    a = mp.mpf(str(alpha))
    b = mp.mpf(str(beta))
    target = mp.mpf(repr(float(probability)))
    low = mp.mpf("0")
    high = mp.mpf("1")
    for _ in range(260):
        middle = (low + high) / 2
        cdf = mp.betainc(a, b, 0, middle, regularized=True)
        if cdf < target:
            low = middle
        else:
            high = middle
    return (low + high) / 2


def fixed_order_records(n: int = 24_000, seed: int = 50057) -> list[dict[str, Any] | None]:
    """Generate a deterministic mixed stream with missing and aggregate forms."""

    rng = random.Random(seed)
    records: list[dict[str, Any] | None] = []
    group_cycle = ("A", "B")
    for index in range(n):
        kind = index % 37
        if kind in (0, 7, 19):
            records.append(None if kind != 19 else {"missing": True, "reason": "absent"})
            continue
        group = group_cycle[index & 1]
        # Bias A toward failures and B toward successes so the direction is
        # stable in the large fixed dataset.
        success_probability = 0.38 if group == "A" else 0.62
        outcome = 1 if rng.random() < success_probability else 0
        if kind in (1, 8, 15):
            records.append({"group": group, "outcome": outcome})
        elif kind in (2, 9):
            records.append({"arm": group, "converted": bool(outcome)})
        elif kind in (3, 10):
            records.append((group, outcome))
        elif kind == 11:
            records.append({"group": group, "success": outcome})
        else:
            records.append({"group_id": group, "y": outcome})
    return records


def fixed_count_cases() -> list[dict[str, Any]]:
    """Adversarial count and scale cases used by the acceptance script."""

    max_u64 = 18_446_744_073_709_551_615
    return [
        {"name": "all_zero", "counts": (0, 0, 0, 0), "scales": ["0.1", "1", "1e-12", "1e-300"]},
        {"name": "zero_success_both", "counts": (0, 10, 0, 12), "scales": ["1e-300", "1e-12", "1", "1e12"]},
        {"name": "zero_failure_a", "counts": (10, 0, 8, 9), "scales": ["1e-300", "1e-12", "1", "1e12"]},
        {"name": "zero_group_b", "counts": (37, 63, 0, 0), "scales": ["1e-300", "1e-12", "1", "1e12"]},
        {"name": "ordinary_balanced", "counts": (120, 80, 108, 92), "scales": ["1e-300", "1e-6", "0.5", "1", "2", "1e6", "1e300"]},
        {"name": "strong_separation", "counts": (200, 20, 20, 200), "scales": ["1e-300", "1e-12", "1", "1e12", "1e300"]},
        {"name": "large_u64_separation", "counts": (max_u64, 0, 0, max_u64), "scales": ["1e-300", "1", "1e12"]},
        {"name": "large_near_balanced", "counts": (max_u64, max_u64, max_u64 - 1, max_u64 + 1), "scales": ["1", "1e6"]},
    ]


def decimal_close(actual: Decimal | Any, expected: Any, *, rel_tol: float = 1e-12, abs_tol: float = 1e-20) -> bool:
    actual_d = Decimal(str(actual))
    expected_d = Decimal(str(expected))
    if actual_d == expected_d:
        return True
    scale = max(abs(expected_d), Decimal("1"))
    return abs(actual_d - expected_d) <= Decimal(str(abs_tol)) + Decimal(str(rel_tol)) * scale
