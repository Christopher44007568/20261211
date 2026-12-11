"""Prior specification for the two-group Beta-Binomial model.

``prior_scale`` is the total prior sample size, or concentration
``alpha + beta``.  With the default mean ``0.5`` the two Beta parameters are
``scale / 2``.  Passing explicit ``prior_alpha`` and ``prior_beta`` overrides
the scale convention and is useful for ``Beta(1, 1)`` or Jeffreys priors.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, localcontext
import math
from typing import Any

from .errors import InvalidPriorError


def _decimal_value(value: Any, name: str) -> Decimal:
    if isinstance(value, Decimal):
        result = value
    elif isinstance(value, bool):
        raise InvalidPriorError(f"{name} must be a positive number, not bool")
    elif isinstance(value, int):
        result = Decimal(value)
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise InvalidPriorError(f"{name} must be finite")
        # str(float) preserves the decimal literal a caller wrote in source.
        result = Decimal(str(value))
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            raise InvalidPriorError(f"{name} is empty")
        try:
            result = Decimal(text)
        except InvalidOperation as exc:
            raise InvalidPriorError(f"{name} is not a decimal number: {value!r}") from exc
    else:
        raise InvalidPriorError(f"{name} has unsupported type {type(value).__name__}")

    if not result.is_finite():
        raise InvalidPriorError(f"{name} must be finite")
    return result


@dataclass(frozen=True)
class PriorSpec:
    """Immutable Beta prior parameters and their original scale contract."""

    alpha: Decimal
    beta: Decimal
    scale: Decimal
    mean: Decimal = Decimal("0.5")
    source: str = "scale"

    @classmethod
    def create(
        cls,
        prior_scale: Any = None,
        *,
        prior_alpha: Any = None,
        prior_beta: Any = None,
        prior_mean: Any = 0.5,
    ) -> "PriorSpec":
        """Create a prior without rounding or replacing the caller's scale."""

        if prior_alpha is not None or prior_beta is not None:
            if prior_alpha is None or prior_beta is None:
                raise InvalidPriorError("prior_alpha and prior_beta must be supplied together")
            alpha = _decimal_value(prior_alpha, "prior_alpha")
            beta = _decimal_value(prior_beta, "prior_beta")
            if alpha <= 0 or beta <= 0:
                raise InvalidPriorError("Beta prior parameters must be positive")
            precision = max(80, len(alpha.as_tuple().digits) + len(beta.as_tuple().digits) + 20)
            with localcontext() as context:
                context.prec = precision
                total = alpha + beta
                mean = alpha / total
            return cls(
                alpha=alpha,
                beta=beta,
                scale=total,
                mean=mean,
                source="alpha_beta",
            )

        if prior_scale is None:
            # Jeffreys prior Beta(1/2, 1/2), whose total concentration is 1.
            scale = Decimal("1")
            mean = Decimal("0.5")
        else:
            scale = _decimal_value(prior_scale, "prior_scale")
            if scale <= 0:
                raise InvalidPriorError("prior_scale must be strictly positive")
            mean = _decimal_value(prior_mean, "prior_mean")
            if not Decimal("0") < mean < Decimal("1"):
                raise InvalidPriorError("prior_mean must lie strictly between 0 and 1")

        precision = max(80, len(scale.as_tuple().digits) + len(mean.as_tuple().digits) + 20)
        with localcontext() as context:
            context.prec = precision
            alpha = scale * mean
            beta = scale * (Decimal("1") - mean)
        if alpha <= 0 or beta <= 0:
            raise InvalidPriorError("the resulting Beta parameters must be positive")
        return cls(alpha=alpha, beta=beta, scale=scale, mean=mean, source="scale")

    @property
    def total_concentration(self) -> Decimal:
        return self.alpha + self.beta
