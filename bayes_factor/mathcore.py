"""Numerical formulas for the Beta-Binomial Bayes factor and Beta intervals."""

from __future__ import annotations

import math
from decimal import Decimal, localcontext
from typing import Any, Sequence

from .errors import NumericalBoundaryError
from .precision import log_beta_decimal, precision_for_arguments
from .prior import PriorSpec


def log_bayes_factor_exact(
    a_success: int,
    a_failure: int,
    b_success: int,
    b_failure: int,
    prior: PriorSpec,
    precision: int | None = None,
) -> Decimal:
    """Return the exact high-precision log Bayes factor.

    The comparison is H1, separate Beta rates for groups A and B, against H0,
    one common Beta rate for the pooled counts.  Binomial combinatorial
    factors are identical under both hypotheses for the fixed labeled groups
    and therefore cancel.
    """

    args = (
        Decimal(a_success),
        Decimal(a_failure),
        Decimal(b_success),
        Decimal(b_failure),
        prior.alpha,
        prior.beta,
    )
    if precision is None:
        precision = precision_for_arguments(args)

    with localcontext() as context:
        context.prec = precision
        context.Emax = 999_999_999
        context.Emin = -999_999_999
        group_a = log_beta_decimal(
            Decimal(a_success) + prior.alpha,
            Decimal(a_failure) + prior.beta,
            precision,
        )
        group_b = log_beta_decimal(
            Decimal(b_success) + prior.alpha,
            Decimal(b_failure) + prior.beta,
            precision,
        )
        pooled = log_beta_decimal(
            Decimal(a_success + b_success) + prior.alpha,
            Decimal(a_failure + b_failure) + prior.beta,
            precision,
        )
        prior_beta = log_beta_decimal(prior.alpha, prior.beta, precision)
        return group_a + group_b - pooled - prior_beta


def log_bayes_factor_float(
    a_success: int,
    a_failure: int,
    b_success: int,
    b_failure: int,
    prior: PriorSpec,
) -> float:
    """Return a float64 log Bayes factor using direct log-Gamma terms."""

    try:
        alpha = float(prior.alpha)
        beta = float(prior.beta)
    except OverflowError as exc:
        raise NumericalBoundaryError("prior parameters are too large for float64") from exc

    def log_beta(x1: int | float, x2: int | float) -> float:
        return math.lgamma(x1) + math.lgamma(x2) - math.lgamma(x1 + x2)

    value = (
        log_beta(a_success + alpha, a_failure + beta)
        + log_beta(b_success + alpha, b_failure + beta)
        - log_beta(a_success + b_success + alpha, a_failure + b_failure + beta)
        - log_beta(alpha, beta)
    )
    if not math.isfinite(value):
        # The Decimal kernel remains the authoritative result for boundary inputs.
        exact = log_bayes_factor_exact(
            a_success, a_failure, b_success, b_failure, prior
        )
        try:
            return float(exact)
        except OverflowError as exc:
            raise NumericalBoundaryError("log evidence is outside float64 range") from exc
    return value


def log_bayes_factor(
    counts: Sequence[int] | Any | None = None,
    prior_scale: Any = 1,
    *,
    prior: PriorSpec | None = None,
    high_precision: bool = False,
    **count_fields: int,
) -> float | Decimal:
    """Convenience function accepting a four-count sequence or keyword counts.

    ``counts`` may be ``(a_success, a_failure, b_success, b_failure)`` or a
    :class:`~bayes_factor.state.CountState`.  Use
    :func:`log_bayes_factor_exact` when a Decimal result is required.
    """

    if prior is None:
        prior = PriorSpec.create(prior_scale)

    if counts is not None:
        if hasattr(counts, "a_success"):
            values = (
                counts.a_success,
                counts.a_failure,
                counts.b_success,
                counts.b_failure,
            )
        else:
            values = tuple(counts)
            if len(values) != 4:
                raise ValueError("counts must contain exactly four integers")
    else:
        try:
            values = (
                count_fields["a_success"],
                count_fields["a_failure"],
                count_fields["b_success"],
                count_fields["b_failure"],
            )
        except KeyError as exc:
            raise ValueError(
                "provide four counts or a CountState"
            ) from exc

    if high_precision:
        return log_bayes_factor_exact(*values, prior)
    return log_bayes_factor_float(*values, prior)


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the regularized incomplete Beta function."""

    max_iterations = 256
    epsilon = 3e-15
    tiny = 1e-300

    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    result = d

    for m in range(1, max_iterations + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        result *= d * c

        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        result *= delta
        if abs(delta - 1.0) < epsilon:
            break
    return result


def log_beta_float_stable(a: float, b: float) -> float:
    """Compute log Beta without subtracting three enormous log-Gamma values."""

    if a <= 0.0 or b <= 0.0:
        raise ValueError("Beta parameters must be positive")
    if a < 20.0 or b < 20.0:
        return math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)

    total = a + b
    # Rearrange the Stirling leading terms as a*log(a/total)+b*log(b/total).
    value = a * math.log(a / total) + b * math.log(b / total)
    value += -0.5 * math.log(a) - 0.5 * math.log(b) + 0.5 * math.log(total)
    value += 0.5 * math.log(2.0 * math.pi)

    def stirling_correction(x: float) -> float:
        inverse = 1.0 / x
        inverse_squared = inverse * inverse
        return (
            inverse / 12.0
            - inverse * inverse_squared / 360.0
            + inverse * inverse_squared * inverse_squared / 1260.0
        )

    value += stirling_correction(a) + stirling_correction(b) - stirling_correction(total)
    return value


def beta_cdf_float(a: float, b: float, x: float) -> float:
    """Regularized Beta CDF ``I_x(a, b)`` in float64."""

    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    if a <= 0 or b <= 0:
        raise ValueError("Beta parameters must be positive")

    log_beta_value = log_beta_float_stable(a, b)
    log_prefactor = -log_beta_value + a * math.log(x) + b * math.log1p(-x)
    if log_prefactor > 709.0:
        beta_density_prefactor = math.inf
    elif log_prefactor < -745.0:
        beta_density_prefactor = 0.0
    else:
        beta_density_prefactor = math.exp(log_prefactor)
    if x < (a + 1.0) / (a + b + 2.0):
        return beta_density_prefactor * _betacf(a, b, x) / a
    return 1.0 - beta_density_prefactor * _betacf(b, a, 1.0 - x) / b


def _beta_quantile_mpmath(a: Decimal, b: Decimal, q: float, digits: int = 120) -> Decimal:
    try:
        import mpmath as mp
    except ImportError as exc:  # pragma: no cover - optional high-precision path
        raise NumericalBoundaryError(
            "extreme Beta quantile requires mpmath or a finite float64 parameter"
        ) from exc

    mp.mp.dps = digits
    alpha = mp.mpf(format(a, "f"))
    beta = mp.mpf(format(b, "f"))
    target = mp.mpf(repr(q))
    low = mp.mpf("0")
    high = mp.mpf("1")
    for _ in range(220):
        middle = (low + high) / 2
        cdf = mp.betainc(alpha, beta, 0, middle, regularized=True)
        if cdf < target:
            low = middle
        else:
            high = middle
    return Decimal(mp.nstr((low + high) / 2, digits))


def beta_quantile(
    alpha: int | float | Decimal,
    beta: int | float | Decimal,
    probability: float = 0.975,
) -> float | Decimal:
    """Compute a Beta quantile.

    The default return is float64.  Decimal parameters at extreme scale use the
    optional high-precision mpmath path when available and return a Decimal.
    """

    q = float(probability)
    if not 0.0 < q < 1.0:
        raise ValueError("quantile probability must lie strictly between 0 and 1")

    if isinstance(alpha, Decimal) or isinstance(beta, Decimal):
        ad = alpha if isinstance(alpha, Decimal) else Decimal(str(alpha))
        bd = beta if isinstance(beta, Decimal) else Decimal(str(beta))
        if ad <= 0 or bd <= 0:
            raise ValueError("Beta parameters must be positive")
        try:
            af = float(ad)
            bf = float(bd)
            if math.isfinite(af) and math.isfinite(bf) and ad.adjusted() < 300 and bd.adjusted() < 300:
                return _beta_quantile_float(af, bf, q)
        except OverflowError:
            pass
        return _beta_quantile_mpmath(ad, bd, q)

    return _beta_quantile_float(float(alpha), float(beta), q)


def _beta_quantile_float(a: float, b: float, q: float) -> float:
    if not math.isfinite(a) or not math.isfinite(b) or a <= 0 or b <= 0:
        raise NumericalBoundaryError("Beta parameters are outside float64 range")
    if min(a, b) >= 1000.0 and max(a, b) > 1_000_000.0:
        return _beta_quantile_cornish_fisher(a, b, q)

    low = 0.0
    high = 1.0
    for _ in range(150):
        middle = (low + high) * 0.5
        cdf = beta_cdf_float(a, b, middle)
        if cdf <= q:
            low = middle
        else:
            high = middle
        if high - low <= 1e-17:
            break
    value = (low + high) * 0.5
    return min(1.0, max(0.0, value))


def normal_quantile_float(p: float) -> float:
    """Acklam's rational approximation to the standard normal quantile."""

    if not 0.0 < p < 1.0:
        raise ValueError("normal quantile probability must be in (0, 1)")

    a = (
        -3.969683028665376e+01, 2.209460984245205e+02,
        -2.759285104469687e+02, 1.383577518672690e+02,
        -3.066479806614716e+01, 2.506628277459239e+00,
    )
    b = (
        -5.447609879822406e+01, 1.615858368580409e+02,
        -1.556989798598866e+02, 6.680131188771972e+01,
        -1.328068155288572e+01,
    )
    c = (
        -7.784894002430293e-03, -3.223964580411365e-01,
        -2.400758277161838e+00, -2.549732539343734e+00,
        4.374664141464968e+00, 2.938163982698783e+00,
    )
    d = (
        7.784695709041462e-03, 3.224671290700398e-01,
        2.445134137142996e+00, 3.754408661907416e+00,
    )
    low_tail = 0.02425
    if p < low_tail:
        q = math.sqrt(-2.0 * math.log(p))
        numerator = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
        denominator = ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
        return numerator / denominator
    if p <= 1.0 - low_tail:
        q = p - 0.5
        r = q * q
        numerator = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
        denominator = (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
        return numerator / denominator
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    numerator = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
    denominator = ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    return -numerator / denominator


def _beta_quantile_cornish_fisher(a: float, b: float, q: float) -> float:
    """Large-parameter Beta quantile via Cornish-Fisher expansion."""

    total = a + b
    mean = a / total
    variance = a * b / (total * total * (total + 1.0))
    sigma = math.sqrt(variance)
    skew = 2.0 * (b - a) * math.sqrt(total + 1.0) / ((total + 2.0) * math.sqrt(a * b))
    excess_kurtosis = (
        6.0 * ((a - b) ** 2 * (total + 1.0) - a * b * (total + 2.0))
        / (a * b * (total + 2.0) * (total + 3.0))
    )
    z = normal_quantile_float(q)
    correction = (
        skew / 6.0 * (z * z - 1.0)
        + excess_kurtosis / 24.0 * (z**3 - 3.0 * z)
        - skew * skew / 36.0 * (2.0 * z**3 - 5.0 * z)
    )
    return min(1.0, max(0.0, mean + sigma * (z + correction)))


def _beta_quantile_scipy(a: float, b: float, q: float) -> float | None:
    try:
        from scipy.stats import beta as scipy_beta
    except ImportError:
        return None
    return float(scipy_beta.ppf(q, a, b))


def beta_interval(
    alpha: int | float | Decimal,
    beta: int | float | Decimal,
    level: float = 0.95,
) -> dict[str, float | Decimal]:
    """Return equal-tail Beta interval endpoints for ``level``."""

    if not 0.0 < level < 1.0:
        raise ValueError("credible level must lie strictly between 0 and 1")
    tail = (1.0 - level) / 2.0
    lower = beta_quantile(alpha, beta, tail)
    upper = beta_quantile(alpha, beta, 1.0 - tail)
    return {"level": level, "lower": lower, "upper": upper}
