"""Public Python API for the one-dimensional weighted Huber estimator."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Iterable, Sequence

from ._native import NativeHuberResult, fit_native, fit_shards_native

DEFAULT_TUNING = 1.345
DEFAULT_CONFIDENCE = 0.95
DEFAULT_TOLERANCE = 1.0e-14
DEFAULT_MAX_ITERATIONS = 200


@dataclass(frozen=True)
class HuberResult:
    """Canonical Huber fit and its robust 100*(1-alpha)% interval."""

    location: float
    scale: float
    mad_scale: float
    fallback_scale: float
    objective_sum: float
    objective_mean: float
    robust_se: float
    confidence: float
    interval_low: float
    interval_high: float
    center_quantile: float
    iterations: int
    converged: bool
    zero_scale: bool
    used_fallback_scale: bool
    input_count: int
    positive_weight_count: int
    unique_count: int
    total_weight: float
    message: str

    @property
    def interval(self) -> tuple[float, float]:
        """Return the confidence interval as ``(lower, upper)``."""
        return self.interval_low, self.interval_high

    @property
    def objective(self) -> float:
        """Weighted mean Huber objective, matching ``objective_mean``."""
        return self.objective_mean

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["interval"] = self.interval
        data["objective"] = self.objective
        return data


def _public_result(native: NativeHuberResult) -> HuberResult:
    return HuberResult(
        location=native.location,
        scale=native.scale,
        mad_scale=native.mad_scale,
        fallback_scale=native.fallback_scale,
        objective_sum=native.objective_sum,
        objective_mean=native.objective_mean,
        robust_se=native.robust_se,
        confidence=native.confidence_level,
        interval_low=native.interval_low,
        interval_high=native.interval_high,
        center_quantile=native.center_quantile,
        iterations=native.iterations,
        converged=native.converged,
        zero_scale=native.zero_scale,
        used_fallback_scale=native.used_fallback_scale,
        input_count=native.input_count,
        positive_weight_count=native.positive_weight_count,
        unique_count=native.unique_count,
        total_weight=native.total_weight,
        message=native.message,
    )


def fit(
    values: Sequence[float],
    weights: Sequence[float] | None = None,
    *,
    tuning: float = DEFAULT_TUNING,
    confidence: float = DEFAULT_CONFIDENCE,
    tolerance: float = DEFAULT_TOLERANCE,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    quantile_rule: str = "boundary",
) -> HuberResult:
    """Fit one weighted one-dimensional Huber location/scale model.

    The default tuning constant ``1.345`` gives 95% Gaussian efficiency for
    the Huber location score when scale is the consistency-corrected MAD.
    """
    native = fit_native(
        values,
        weights,
        tuning=tuning,
        confidence=confidence,
        tolerance=tolerance,
        max_iterations=max_iterations,
        quantile_rule=quantile_rule,
    )
    return _public_result(native)


def fit_shards(
    shards: Iterable[tuple[Sequence[float], Sequence[float] | None]],
    *,
    tuning: float = DEFAULT_TUNING,
    confidence: float = DEFAULT_CONFIDENCE,
    tolerance: float = DEFAULT_TOLERANCE,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    quantile_rule: str = "boundary",
) -> HuberResult:
    """Merge arbitrary shards and fit the resulting weighted multiset.

    Each shard is ``(values, weights)``. A shard may use ``None`` for equal
    weights. The native engine sorts the canonical weighted values, so
    shard boundaries, shard order and record order do not change the result.
    """
    shard_list = list(shards)
    native = fit_shards_native(
        shard_list,
        tuning=tuning,
        confidence=confidence,
        tolerance=tolerance,
        max_iterations=max_iterations,
        quantile_rule=quantile_rule,
    )
    return _public_result(native)


def merge_shards(
    shards: Iterable[tuple[Sequence[float], Sequence[float] | None]],
    **kwargs: object,
) -> HuberResult:
    """Alias for :func:`fit_shards`."""
    return fit_shards(shards, **kwargs)  # type: ignore[arg-type]


class HuberEstimator:
    """Configurable reusable Huber estimator."""

    def __init__(
        self,
        *,
        tuning: float = DEFAULT_TUNING,
        confidence: float = DEFAULT_CONFIDENCE,
        tolerance: float = DEFAULT_TOLERANCE,
        max_iterations: int = DEFAULT_MAX_ITERATIONS,
        quantile_rule: str = "boundary",
    ) -> None:
        self.tuning = tuning
        self.confidence = confidence
        self.tolerance = tolerance
        self.max_iterations = max_iterations
        self.quantile_rule = quantile_rule

    def fit(
        self,
        values: Sequence[float],
        weights: Sequence[float] | None = None,
    ) -> HuberResult:
        return fit(
            values,
            weights,
            tuning=self.tuning,
            confidence=self.confidence,
            tolerance=self.tolerance,
            max_iterations=self.max_iterations,
            quantile_rule=self.quantile_rule,
        )

    def fit_shards(
        self,
        shards: Iterable[tuple[Sequence[float], Sequence[float] | None]],
    ) -> HuberResult:
        return fit_shards(
            shards,
            tuning=self.tuning,
            confidence=self.confidence,
            tolerance=self.tolerance,
            max_iterations=self.max_iterations,
            quantile_rule=self.quantile_rule,
        )
