"""High-precision log-Gamma helpers using only the Python standard library."""

from __future__ import annotations

from decimal import Decimal, localcontext
from fractions import Fraction
from functools import lru_cache
from typing import Iterable

from .decimal_pi import decimal_pi


@lru_cache(maxsize=1)
def _stirling_coefficients(count: int = 14) -> tuple[Decimal, ...]:
    """Return ``B_{2k}/(2k(2k-1))`` for the Stirling log-Gamma series."""

    bernoulli: list[Fraction] = [Fraction(0) for _ in range(2 * count + 1)]
    bernoulli[0] = Fraction(1)
    for m in range(1, len(bernoulli)):
        total = Fraction(0)
        for k in range(m):
            total += Fraction(_comb(m + 1, k)) * bernoulli[k]
        bernoulli[m] = -total / Fraction(m + 1)

    coefficients: list[Decimal] = []
    for k in range(1, count + 1):
        fraction = bernoulli[2 * k] / Fraction(2 * k * (2 * k - 1))
        coefficients.append(Decimal(fraction.numerator) / Decimal(fraction.denominator))
    return tuple(coefficients)


def _comb(n: int, k: int) -> int:
    if k < 0 or k > n:
        return 0
    k = min(k, n - k)
    value = 1
    for i in range(1, k + 1):
        value = value * (n - k + i) // i
    return value


def precision_for_arguments(values: Iterable[Decimal], base: int = 160) -> int:
    """Choose enough Decimal digits for large-scale cancellation."""

    exponent = 0
    for value in values:
        if value.is_finite() and value != 0:
            exponent = max(exponent, max(0, value.adjusted()))
    # A log-Gamma term has roughly x*log(x) magnitude.  The extra guard digits
    # keep a tiny residual after subtracting terms at an extreme prior scale.
    return min(4000, max(base, exponent * 3 + 220))


def lgamma_decimal(value: Decimal, precision: int | None = None) -> Decimal:
    """Compute log(Gamma(value)) with Decimal Stirling plus recurrence.

    The function is intended for result-time verification, not the hot update
    path.  It supports very small positive arguments and very large integer or
    decimal counts without converting them to float.
    """

    x = value if isinstance(value, Decimal) else Decimal(value)
    if not x.is_finite() or x <= 0:
        raise ValueError("lgamma_decimal requires a positive finite value")

    if precision is None:
        precision = precision_for_arguments((x,))

    with localcontext() as context:
        context.prec = precision
        context.Emax = 999_999_999
        context.Emin = -999_999_999

        shifted = x
        shifts = 0
        while shifted < Decimal("20"):
            shifted += 1
            shifts += 1

        pi_value = decimal_pi(precision)
        log_two_pi = (Decimal(2) * pi_value).ln()
        result = (shifted - Decimal("0.5")) * shifted.ln() - shifted + Decimal("0.5") * log_two_pi

        inverse = Decimal(1) / shifted
        power = inverse
        for coefficient in _stirling_coefficients():
            result += coefficient * power
            power *= inverse * inverse

        for index in range(shifts):
            result -= (x + Decimal(index)).ln()
        return result


def log_beta_decimal(alpha: Decimal, beta: Decimal, precision: int | None = None) -> Decimal:
    """Return log(Beta(alpha, beta)) using high-precision log-Gamma."""

    if precision is None:
        precision = precision_for_arguments((alpha, beta, alpha + beta))
    with localcontext() as context:
        context.prec = precision
        context.Emax = 999_999_999
        context.Emin = -999_999_999
        return (
            lgamma_decimal(alpha, precision)
            + lgamma_decimal(beta, precision)
            - lgamma_decimal(alpha + beta, precision)
        )
