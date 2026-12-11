"""Deterministic confidence intervals and support states.

The transition counts are integers. The interval calculation happens only when
a report is requested, so shard order and checkpoint recovery cannot change
the underlying counts or the resulting intervals.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


DEFAULT_CONFIDENCE_LEVEL = 0.95
DEFAULT_MIN_ROW_SUPPORT = 30


def normal_quantile(probability: float) -> float:
    """Approximate the standard-normal quantile using Acklam's algorithm."""

    if not 0.0 < probability < 1.0:
        raise ValueError("probability must be strictly between 0 and 1")

    a = [
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    ]
    b = [
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    ]
    c = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    ]
    d = [
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    ]

    p_low = 0.02425
    p_high = 1.0 - p_low

    if probability < p_low:
        q = math.sqrt(-2.0 * math.log(probability))
        numerator = (
            (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
        )
        denominator = ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
        return numerator / denominator

    if probability <= p_high:
        q = probability - 0.5
        r = q * q
        numerator = (
            (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
        )
        denominator = (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
        return numerator / denominator

    q = math.sqrt(-2.0 * math.log(1.0 - probability))
    numerator = (
        (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
    )
    denominator = ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    return -numerator / denominator


@dataclass(frozen=True)
class WilsonInterval:
    lower: float | None
    upper: float | None
    center: float | None
    method: str = "wilson_score"


def wilson_interval(count: int, total: int, confidence_level: float = DEFAULT_CONFIDENCE_LEVEL) -> WilsonInterval:
    """Return a Wilson score interval for one multinomial edge probability."""

    if total <= 0:
        return WilsonInterval(None, None, None)

    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must be between 0 and 1")

    z = normal_quantile(0.5 + confidence_level / 2.0)
    probability = count / total
    z_squared = z * z
    denominator = 1.0 + z_squared / total
    center = (probability + z_squared / (2.0 * total)) / denominator
    half_width = (
        z
        * math.sqrt(
            probability * (1.0 - probability) / total
            + z_squared / (4.0 * total * total)
        )
        / denominator
    )
    return WilsonInterval(
        lower=max(0.0, center - half_width),
        upper=min(1.0, center + half_width),
        center=center,
    )


def support_status(total: int, min_support: int = DEFAULT_MIN_ROW_SUPPORT) -> str:
    """Classify a source row by its number of observed outgoing transitions."""

    if total <= 0:
        return "no_outgoing_transitions"
    if total < min_support:
        return "low_support"
    return "supported"
