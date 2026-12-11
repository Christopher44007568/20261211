"""Small decimal high-precision DFT oracle used by the contract tests.

The production kernel is binary64 C++.  This oracle uses Decimal Taylor
series so that the 1e-7 acceptance threshold is not measured against another
ordinary double-precision implementation.  It is intentionally limited to
small lengths because Decimal trigonometry is not a benchmark path.
"""

from __future__ import annotations

import math
from decimal import Decimal, getcontext
from typing import Iterable, Sequence

PI = Decimal(
    "3.1415926535897932384626433832795028841971693993751058209749445923078164062862089986280348253421170679"
)
TWO_PI = 2 * PI


def _reduce_angle(angle: Decimal) -> Decimal:
    reduced = angle % TWO_PI
    if reduced > PI:
        reduced -= TWO_PI
    elif reduced < -PI:
        reduced += TWO_PI
    return reduced


def sin_decimal(angle: Decimal, precision: int = 70) -> Decimal:
    context = getcontext()
    old_precision = context.prec
    context.prec = precision
    try:
        x = _reduce_angle(angle)
        x_squared = x * x
        term = x
        total = x
        denominator_index = 1
        threshold = Decimal(10) ** (-(precision - 12))
        while abs(term) > threshold:
            term *= -x_squared / (
                Decimal(2 * denominator_index)
                * Decimal(2 * denominator_index + 1)
            )
            total += term
            denominator_index += 1
        return total
    finally:
        context.prec = old_precision


def cos_decimal(angle: Decimal, precision: int = 70) -> Decimal:
    context = getcontext()
    old_precision = context.prec
    context.prec = precision
    try:
        x = _reduce_angle(angle)
        x_squared = x * x
        term = Decimal(1)
        total = Decimal(1)
        denominator_index = 0
        threshold = Decimal(10) ** (-(precision - 12))
        while abs(term) > threshold:
            denominator_index += 1
            term *= -x_squared / (
                Decimal(2 * denominator_index - 1)
                * Decimal(2 * denominator_index)
            )
            total += term
        return total
    finally:
        context.prec = old_precision


def high_precision_dft(values: Sequence[complex], precision: int = 70) -> list[tuple[Decimal, Decimal]]:
    """Return the conventional forward DFT as ``(real, imaginary)`` Decimals."""
    getcontext().prec = precision
    n = len(values)
    result: list[tuple[Decimal, Decimal]] = []

    for k in range(n):
        real_sum = Decimal(0)
        imag_sum = Decimal(0)
        for j, value in enumerate(values):
            real = Decimal.from_float(complex(value).real)
            imag = Decimal.from_float(complex(value).imag)
            angle = Decimal(-2) * PI * Decimal(k) * Decimal(j) / Decimal(n)
            cosine = cos_decimal(angle, precision)
            sine = sin_decimal(angle, precision)

            real_sum += real * cosine - imag * sine
            imag_sum += real * sine + imag * cosine
        result.append((real_sum, imag_sum))
    return result


def spectrum_relative_error(actual: Iterable[complex], expected: Sequence[tuple[Decimal, Decimal]]) -> float:
    """Return max bin error normalized by the largest reference bin magnitude."""
    actual_list = list(actual)
    if len(actual_list) != len(expected):
        raise ValueError("actual and reference spectrum lengths differ")

    maximum_error = 0.0
    maximum_reference = 0.0
    for value, (expected_real, expected_imag) in zip(actual_list, expected):
        reference_real = float(expected_real)
        reference_imag = float(expected_imag)
        reference_magnitude = math.hypot(reference_real, reference_imag)
        maximum_reference = max(maximum_reference, reference_magnitude)
        error = abs(
            complex(value.real, value.imag)
            - complex(reference_real, reference_imag)
        )
        maximum_error = max(maximum_error, error)

    denominator = max(maximum_reference, 1.0e-300)
    return maximum_error / denominator
