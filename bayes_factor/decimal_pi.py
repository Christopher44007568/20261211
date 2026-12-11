"""Compute pi with Decimal and the Chudnovsky series."""

from __future__ import annotations

from decimal import Decimal, localcontext
from functools import lru_cache


@lru_cache(maxsize=8)
def decimal_pi(precision: int) -> Decimal:
    """Return pi rounded to ``precision`` significant decimal digits."""

    with localcontext() as context:
        context.prec = precision + 20
        context.Emax = 999_999_999
        context.Emin = -999_999_999

        a_constant = Decimal(135_914_09)
        b_linear = Decimal(545_140_134)
        c_denominator = Decimal(640_320) ** 3
        sqrt_10005 = Decimal(10_005).sqrt()

        term = a_constant
        series = term
        k = 0
        target_error = Decimal(10) ** (-precision + 5)

        while True:
            k += 1
            factorial_ratio = Decimal(1)
            for factor in range(6 * k - 5, 6 * k + 1):
                factorial_ratio *= Decimal(factor)

            triple_ratio = Decimal(1)
            for factor in range(3 * k - 2, 3 * k + 1):
                triple_ratio *= Decimal(factor)

            term *= -factorial_ratio
            term /= triple_ratio * Decimal(k) ** 3 * c_denominator
            term *= (a_constant + b_linear * Decimal(k)) / (
                a_constant + b_linear * Decimal(k - 1)
            )
            series += term

            if abs(term) < target_error:
                break

        pi_value = Decimal(426_880) * sqrt_10005 / series
        return +pi_value
