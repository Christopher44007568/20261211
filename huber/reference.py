"""Independent stdlib reference for the weighted Huber estimator.

This implementation deliberately uses plain Python floating-point loops and
the standard-library normal distribution.  It shares the published
mathematical contract with the C++ core but not its code or summation
strategy.  The acceptance suite compares the native ABI against this oracle.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist
from typing import Sequence

MAD_CONSISTENCY = 1.482602218505602
NORMAL_95 = NormalDist().inv_cdf(0.975)


@dataclass(frozen=True)
class ReferenceResult:
    location: float
    scale: float
    mad_scale: float
    fallback_scale: float
    objective_sum: float
    objective_mean: float
    robust_se: float
    interval_low: float
    interval_high: float
    center_quantile: float
    iterations: int
    converged: bool
    zero_scale: bool
    used_fallback_scale: bool

    def as_dict(self) -> dict[str, float | int | bool]:
        return dict(self.__dict__)


def _weighted_median(
    values: Sequence[tuple[float, float]],
    total_weight: float,
    rule: str = "boundary",
) -> float:
    ordered = sorted(values, key=lambda item: item[0])
    half = total_weight / 2.0
    cumulative = 0.0
    chosen = len(ordered) - 1

    for index, (value, weight) in enumerate(ordered):
        cumulative += weight
        if cumulative >= half:
            chosen = index
            break

    if rule == "boundary" and chosen + 1 < len(ordered):
        tolerance = 1e-15 * max(
            1.0, abs(total_weight), abs(half), abs(cumulative)
        )
        if abs(cumulative - half) <= tolerance:
            left = ordered[chosen][0]
            right = ordered[chosen + 1][0]
            return left + (right - left) / 2.0
    return ordered[chosen][0]


def _aggregate(
    values: Sequence[float], weights: Sequence[float] | None
) -> tuple[list[tuple[float, float, float]], float, int]:
    if weights is None:
        weights = [1.0] * len(values)
    if len(weights) != len(values):
        raise ValueError("values and weights must have the same length")

    grouped: dict[float, list[float]] = {}
    positive_count = 0
    for value, weight in zip(values, weights):
        if not math.isfinite(value):
            raise ValueError("values must be finite")
        if not math.isfinite(weight) or weight < 0:
            raise ValueError("weights must be finite and non-negative")
        if weight == 0.0:
            continue
        positive_count += 1
        if value not in grouped:
            grouped[value] = [0.0, 0.0]
        grouped[value][0] += weight
        grouped[value][1] += weight * weight

    points = [
        (value, mass[0], mass[1]) for value, mass in sorted(grouped.items())
    ]
    total_weight = math.fsum(point[1] for point in points)
    return points, total_weight, positive_count


def fit_huber(
    values: Sequence[float],
    weights: Sequence[float] | None = None,
    tuning: float = 1.345,
    confidence: float = 0.95,
    tolerance: float = 1e-14,
    max_iterations: int = 200,
    quantile_rule: str = "boundary",
) -> ReferenceResult:
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between 0 and 1")
    if tuning <= 0:
        raise ValueError("tuning must be positive")

    points, total_weight, positive_count = _aggregate(values, weights)
    if positive_count == 0:
        raise ValueError("at least one positive-weight record is required")

    median_pairs = [(value, weight) for value, weight, _ in points]
    center = _weighted_median(median_pairs, total_weight, quantile_rule)
    deviation_pairs = [
        (abs(value - center), weight) for value, weight, _ in points
    ]
    mad = _weighted_median(deviation_pairs, total_weight, quantile_rule)
    mad_scale = mad * MAD_CONSISTENCY

    scale = mad_scale
    fallback_scale = 0.0
    used_fallback = False
    zero_scale = False
    if not math.isfinite(scale) or scale <= 0.0:
        data_range = points[-1][0] - points[0][0]
        if data_range > 0 and math.isfinite(data_range):
            fallback_scale = 1e-12 * data_range
        if fallback_scale > 0 and math.isfinite(fallback_scale):
            scale = fallback_scale
            used_fallback = True
        else:
            scale = 0.0
            zero_scale = True

    iterations = 0
    converged = True
    if scale > 0.0:
        clip_distance = tuning * scale
        converged = False
        for iteration in range(1, max_iterations + 1):
            weighted_weight_sum = 0.0
            weighted_value_sum = 0.0
            for value, weight, _ in points:
                residual = value - center
                absolute_residual = abs(residual)
                robustness = 1.0
                if absolute_residual > clip_distance:
                    robustness = clip_distance / absolute_residual
                effective_weight = weight * robustness
                weighted_weight_sum += effective_weight
                weighted_value_sum += effective_weight * value

            next_center = weighted_value_sum / weighted_weight_sum
            change = abs(next_center - center)
            center = next_center
            iterations = iteration
            if change <= tolerance * max(1.0, abs(center), abs(next_center)):
                converged = True
                break

    objective_sum = 0.0
    derivative_weight_sum = 0.0
    sandwich_meat = 0.0
    cdf_weight = 0.0

    for value, weight, weight_square in points:
        psi = 0.0
        psi_derivative = 1.0
        rho = 0.0
        if scale > 0.0:
            standardized = (value - center) / scale
            absolute_z = abs(standardized)
            if absolute_z <= tuning:
                psi = standardized
                psi_derivative = 1.0
                rho = 0.5 * standardized * standardized
            else:
                psi = tuning if standardized >= 0 else -tuning
                psi_derivative = 0.0
                rho = tuning * absolute_z - 0.5 * tuning * tuning

        objective_sum += weight * rho
        derivative_weight_sum += weight * psi_derivative
        # weight_square is sum(w_i^2) inside this grouped value. A zero score
        # contributes zero even when an extreme weight made weight_square inf.
        if psi != 0.0:
            sandwich_meat += weight_square * psi * psi
        quantile_tolerance = 1e-12 * max(
            1.0, abs(center), abs(value)
        )
        if value <= center + quantile_tolerance:
            cdf_weight += weight

    se = 0.0
    if scale > 0 and derivative_weight_sum != 0:
        se = scale * math.sqrt(sandwich_meat) / abs(derivative_weight_sum)

    critical = NormalDist().inv_cdf(1.0 - (1.0 - confidence) / 2.0)
    margin = critical * se

    return ReferenceResult(
        location=center,
        scale=scale,
        mad_scale=mad_scale,
        fallback_scale=fallback_scale,
        objective_sum=objective_sum,
        objective_mean=objective_sum / total_weight,
        robust_se=se,
        interval_low=center - margin,
        interval_high=center + margin,
        center_quantile=cdf_weight / total_weight,
        iterations=iterations,
        converged=converged,
        zero_scale=zero_scale,
        used_fallback_scale=used_fallback,
    )
