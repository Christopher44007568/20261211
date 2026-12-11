"""Independent high-precision reference for weighted empirical likelihood.

The oracle uses Python's decimal module with 70 significant digits and a
separate bracketed Newton/bisection implementation.  It is intentionally
independent of the C++ summation and root-finding code.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import Decimal, getcontext
from typing import Optional, Sequence

getcontext().prec = 70

# The 95% chi-square-one critical value is (Phi^{-1}(0.975))^2.  The C++
# engine computes the same quantile with long-double erf bisection.
CHI2_1_095 = Decimal("3.841458820694124562117138")


@dataclass(frozen=True)
class ReferenceResult:
    status: str
    converged: bool
    center: float
    lower: float
    upper: float
    critical: float
    lambda_lower: float
    lambda_upper: float
    statistic_lower: float
    statistic_upper: float
    valid_count: int
    missing_count: int
    zero_weight_count: int
    lambda_iterations_lower: int
    lambda_iterations_upper: int
    endpoint_evaluations_lower: int
    endpoint_evaluations_upper: int
    message: str

    def as_dict(self) -> dict[str, object]:
        return dict(self.__dict__)


def _decimal_float(value: float) -> Decimal:
    # Decimal(float) preserves the exact binary input, matching the values the
    # C++ ABI receives after ctypes conversion.
    return Decimal(float(value))


def _prepare(
    values: Sequence[float],
    weights: Optional[Sequence[float]],
    observed: Optional[Sequence[int]],
) -> tuple[list[tuple[Decimal, Decimal]], int, int, int, Decimal, Decimal]:
    if weights is not None and len(weights) != len(values):
        raise ValueError("values and weights must have equal length")
    if observed is not None and len(observed) != len(values):
        raise ValueError("values and observed must have equal length")

    points: list[tuple[Decimal, Decimal]] = []
    missing = 0
    zero_weight = 0

    for index, raw_value in enumerate(values):
        if observed is not None and int(observed[index]) == 0:
            missing += 1
            continue
        if isinstance(raw_value, float) and math.isnan(raw_value):
            missing += 1
            continue
        if not math.isfinite(float(raw_value)):
            raise ValueError("non-finite observations are not supported")

        raw_weight = 1.0 if weights is None else float(weights[index])
        if not math.isfinite(raw_weight) or raw_weight < 0.0:
            raise ValueError("weights must be finite and non-negative")
        if raw_weight == 0.0:
            zero_weight += 1
            continue

        points.append((_decimal_float(raw_value), _decimal_float(raw_weight)))

    if not points:
        if zero_weight and missing == 0:
            raise ValueError("all weights are zero")
        raise ValueError("no observed positive-weight records")

    total_weight = sum((weight for _, weight in points), Decimal(0))
    weighted_sum = sum((weight * value for value, weight in points), Decimal(0))
    center = weighted_sum / total_weight
    return points, len(points), missing, zero_weight, total_weight, center


def prepare_sample(
    values: Sequence[float],
    weights: Optional[Sequence[float]] = None,
    observed: Optional[Sequence[int]] = None,
) -> dict[str, object]:
    points, valid, missing, zero_weight, total_weight, center = _prepare(
        values, weights, observed
    )
    minimum = min(value for value, _ in points)
    maximum = max(value for value, _ in points)
    return {
        "points": points,
        "valid": valid,
        "missing": missing,
        "zero_weight": zero_weight,
        "total_weight": total_weight,
        "center": center,
        "minimum": minimum,
        "maximum": maximum,
        "constant": minimum == maximum,
    }


def _profile_at_lambda(
    parameter: Decimal,
    lambda_value: Decimal,
    points: Sequence[tuple[Decimal, Decimal]],
) -> tuple[Decimal, Decimal, Decimal]:
    constraint = Decimal(0)
    derivative = Decimal(0)
    absolute_moment = Decimal(0)
    statistic = Decimal(0)

    for value, weight in points:
        deviation = value - parameter
        denominator = Decimal(1) + lambda_value * deviation
        if denominator <= 0:
            raise ArithmeticError("EL denominator is non-positive")
        constraint += weight * deviation / denominator
        derivative += weight * deviation * deviation / (denominator * denominator)
        absolute_moment += abs(weight * deviation)
        denominator_log = denominator.ln()
        statistic += Decimal(2) * weight * denominator_log

    residual = abs(constraint) / max(absolute_moment, Decimal("1e-70"))
    return constraint, derivative, statistic, residual


def solve_lambda(
    parameter: Decimal,
    sample: dict[str, object],
    tolerance: Decimal = Decimal("1e-42"),
    max_iterations: int = 120,
) -> tuple[Decimal, Decimal, int, Decimal]:
    points = sample["points"]  # type: ignore[assignment]
    if bool(sample["constant"]):
        return Decimal(0), Decimal(0), 0, Decimal(0)

    minimum = sample["minimum"]  # type: ignore[assignment]
    maximum = sample["maximum"]  # type: ignore[assignment]
    positive_span = maximum - parameter
    negative_span = parameter - minimum
    if positive_span <= 0 or negative_span <= 0:
        raise ArithmeticError("parameter outside weighted support")

    lower_bound = -Decimal(1) / positive_span
    upper_bound = Decimal(1) / negative_span
    lambda_value = Decimal(0)
    last_statistic = Decimal(0)

    for iteration in range(1, max_iterations + 1):
        constraint, derivative, statistic, residual = _profile_at_lambda(
            parameter, lambda_value, points
        )
        last_statistic = statistic
        if residual <= tolerance:
            return lambda_value, statistic, iteration, residual

        if constraint > 0:
            lower_bound = lambda_value
        elif constraint < 0:
            upper_bound = lambda_value

        newton_candidate = lambda_value - constraint / (-derivative)
        margin = Decimal("1e-55") * max(
            Decimal(1), abs(lower_bound), abs(upper_bound), abs(lambda_value)
        )
        safe_lower = lower_bound + margin
        safe_upper = upper_bound - margin
        if (
            not newton_candidate.is_finite()
            or newton_candidate <= safe_lower
            or newton_candidate >= safe_upper
            or safe_lower >= safe_upper
        ):
            lambda_value = (lower_bound + upper_bound) / Decimal(2)
        else:
            lambda_value = newton_candidate

    # Deterministic bisection fallback gives a high-precision answer even on
    # adversarial scales where the damped Newton path is slow.
    left = -Decimal(1) / (maximum - parameter)
    right = Decimal(1) / (parameter - minimum)
    for _ in range(100):
        middle = (left + right) / Decimal(2)
        constraint, _, statistic, residual = _profile_at_lambda(
            parameter, middle, points
        )
        last_statistic = statistic
        if residual <= tolerance:
            return middle, statistic, max_iterations, residual
        if constraint > 0:
            left = middle
        else:
            right = middle

    raise RuntimeError("Decimal lambda solver did not converge")


def _endpoint(
    side: int,
    sample: dict[str, object],
    critical: Decimal,
    endpoint_tolerance: Decimal = Decimal("1e-48"),
) -> tuple[Decimal, Decimal, int, int]:
    center = sample["center"]  # type: ignore[assignment]
    extreme = sample["minimum"] if side < 0 else sample["maximum"]  # type: ignore[assignment]
    displacement = extreme - center
    if displacement == 0:
        return center, Decimal(0), 0, 0

    def parameter(fraction: Decimal) -> Decimal:
        return center + fraction * displacement

    inner = Decimal(0)
    outer = Decimal("0.5")
    evaluations = 0
    outer_report: tuple[Decimal, Decimal, int, Decimal] | None = None

    for _ in range(80):
        evaluations += 1
        report = solve_lambda(parameter(outer), sample)
        outer_report = report
        if report[1] >= critical:
            break
        inner = outer
        outer += (Decimal(1) - outer) / Decimal(2)
        if outer >= Decimal(1):
            outer = Decimal("0.99999999999999999999999999999999999999999999999999")
            break

    if outer_report is None:
        raise RuntimeError("failed to bracket reference endpoint")

    low, high = inner, outer
    lambda_iterations = 0
    for _ in range(70):
        middle = (low + high) / Decimal(2)
        evaluations += 1
        lambda_value, statistic, iterations, _ = solve_lambda(
            parameter(middle), sample
        )
        lambda_iterations = max(lambda_iterations, iterations)
        if statistic < critical:
            low = middle
        else:
            high = middle
        width = high - low
        scale = max(Decimal(1), abs(low), abs(high))
        if width <= endpoint_tolerance * scale or width == 0:
            break

    root_fraction = (low + high) / Decimal(2)
    root_parameter = parameter(root_fraction)
    lambda_value, statistic, iterations, residual = solve_lambda(
        root_parameter, sample
    )
    evaluations += 1
    return root_parameter, statistic, evaluations, iterations


def empirical_likelihood_interval(
    values: Sequence[float],
    weights: Optional[Sequence[float]] = None,
    observed: Optional[Sequence[int]] = None,
    confidence: float = 0.95,
) -> ReferenceResult:
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")

    sample = prepare_sample(values, weights, observed)
    if abs(confidence - 0.95) >= 1e-12:
        raise ValueError("this oracle validates the required 95% level")
    critical = CHI2_1_095

    center = float(sample["center"])
    if bool(sample["constant"]):
        value = float(sample["minimum"])
        return ReferenceResult(
            status="degenerate_constant",
            converged=True,
            center=value,
            lower=value,
            upper=value,
            critical=float(critical),
            lambda_lower=0.0,
            lambda_upper=0.0,
            statistic_lower=0.0,
            statistic_upper=0.0,
            valid_count=int(sample["valid"]),
            missing_count=int(sample["missing"]),
            zero_weight_count=int(sample["zero_weight"]),
            lambda_iterations_lower=0,
            lambda_iterations_upper=0,
            endpoint_evaluations_lower=0,
            endpoint_evaluations_upper=0,
            message="zero-variance point interval",
        )

    lower_parameter, lower_statistic, lower_evals, lower_iters = _endpoint(
        -1, sample, critical
    )
    upper_parameter, upper_statistic, upper_evals, upper_iters = _endpoint(
        +1, sample, critical
    )
    lower_lambda, _, _, lower_residual = solve_lambda(lower_parameter, sample)
    upper_lambda, _, _, upper_residual = solve_lambda(upper_parameter, sample)

    return ReferenceResult(
        status="ok",
        converged=True,
        center=center,
        lower=float(lower_parameter),
        upper=float(upper_parameter),
        critical=float(critical),
        lambda_lower=float(lower_lambda),
        lambda_upper=float(upper_lambda),
        statistic_lower=float(lower_statistic),
        statistic_upper=float(upper_statistic),
        valid_count=int(sample["valid"]),
        missing_count=int(sample["missing"]),
        zero_weight_count=int(sample["zero_weight"]),
        lambda_iterations_lower=lower_iters,
        lambda_iterations_upper=upper_iters,
        endpoint_evaluations_lower=lower_evals,
        endpoint_evaluations_upper=upper_evals,
        message="Decimal reference converged",
    )


if __name__ == "__main__":
    for case in (
        [0.0, 1.0, 2.0, 3.0],
        [1.0, 2.0, float("nan"), 4.0],
        [0.0, 1.0, 2.0, 1.0e12],
    ):
        print(empirical_likelihood_interval(case).as_dict())
