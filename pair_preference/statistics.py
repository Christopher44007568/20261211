"""High-precision statistics and Wilson confidence intervals."""

from __future__ import annotations

from decimal import Decimal, getcontext
from typing import Any


getcontext().prec = 60


NORMAL_QUANTILES: dict[float, Decimal] = {
    0.90: Decimal("1.644853626951472227310562085868"),
    0.95: Decimal("1.959963984540054235526430224949"),
    0.99: Decimal("2.575829303548900803827260819264"),
}


def decimal_ratio(numerator: int, denominator: int) -> Decimal | None:
    if denominator <= 0:
        return None
    return Decimal(numerator) / Decimal(denominator)


def wilson_interval(
    successes: int,
    trials: int,
    confidence: float = 0.95,
) -> tuple[float | None, float | None]:
    """Return a Wilson score interval as Python floats.

    Counts are integers, so the interval is computed once at finalization with
    60-digit Decimal arithmetic. Streaming and whole-batch paths call the same
    function and therefore cannot drift through incremental floating sums.
    """
    if trials <= 0:
        return None, None

    z = NORMAL_QUANTILES.get(confidence)
    if z is None:
        raise ValueError(f"Unsupported confidence level: {confidence}")

    n = Decimal(trials)
    x = Decimal(successes)
    p = x / n
    z2 = z * z

    denominator = Decimal(1) + z2 / n
    center = (p + z2 / (Decimal(2) * n)) / denominator
    variance_term = p * (Decimal(1) - p) / n + z2 / (Decimal(4) * n * n)
    half_width = z * variance_term.sqrt() / denominator

    lower = max(Decimal(0), center - half_width)
    upper = min(Decimal(1), center + half_width)
    return float(lower), float(upper)


def confidence_dict(
    successes: int,
    trials: int,
    confidence: float = 0.95,
) -> dict[str, Any]:
    lower, upper = wilson_interval(successes, trials, confidence)
    return {
        "method": "wilson_score",
        "confidence": confidence,
        "successes": successes,
        "trials": trials,
        "lower": lower,
        "upper": upper,
    }
