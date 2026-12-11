"""Streaming tracker and report objects."""

from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Iterable

from .mathcore import beta_interval, log_bayes_factor_exact
from .precision import precision_for_arguments
from .prior import PriorSpec
from .records import apply_many, normalize_group, normalize_outcome
from .state import CountState, ShardSummary


DIRECTION_FAVOR_SEPARATE = "favor_separate_rates"
DIRECTION_FAVOR_COMMON = "favor_common_rate"
DIRECTION_TIE = "tie"


@dataclass(frozen=True)
class IntervalReport:
    level: float
    lower: float | Decimal
    upper: float | Decimal
    alpha: Decimal
    beta: Decimal

    def to_dict(self) -> dict[str, Any]:
        return {
            "level": self.level,
            "lower": self.lower,
            "upper": self.upper,
            "posterior_alpha": self.alpha,
            "posterior_beta": self.beta,
        }


@dataclass(frozen=True)
class BayesFactorReport:
    """Complete point, direction, effective-sample and interval result."""

    counts: CountState
    prior: PriorSpec
    credible_level: float
    log_evidence_difference: float
    log_evidence_difference_decimal: Decimal
    direction: str
    direction_code: int
    bayes_factor: float | None
    effective_sample_sizes: dict[str, Decimal]
    posterior_parameters: dict[str, dict[str, Decimal]]
    intervals: dict[str, IntervalReport]
    missing_updates: int
    evidence_updates: int

    @property
    def log_bayes_factor(self) -> float:
        return self.log_evidence_difference

    @property
    def log_bayes_factor_decimal(self) -> Decimal:
        return self.log_evidence_difference_decimal

    @property
    def effective_sample_size(self) -> Decimal:
        """Total posterior concentration for the pooled common-rate model."""
        return self.effective_sample_sizes["common"]

    @property
    def interval(self) -> IntervalReport:
        """Convenience access to the Group A posterior interval."""
        return self.intervals["A"]

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": "beta_binomial_two_groups",
            "log_evidence_difference": self.log_evidence_difference,
            "log_evidence_difference_decimal": format(
                self.log_evidence_difference_decimal, "f"
            ),
            "log_bayes_factor": self.log_evidence_difference,
            "log_bayes_factor_decimal": format(
                self.log_evidence_difference_decimal, "f"
            ),
            "bayes_factor": self.bayes_factor,
            "direction": self.direction,
            "direction_code": self.direction_code,
            "credible_level": self.credible_level,
            "counts": self.counts.to_dict(),
            "missing_updates": self.missing_updates,
            "evidence_updates": self.evidence_updates,
            "prior": {
                "scale": format(self.prior.scale, "f"),
                "mean": format(self.prior.mean, "f"),
                "alpha": format(self.prior.alpha, "f"),
                "beta": format(self.prior.beta, "f"),
                "source": self.prior.source,
            },
            "effective_sample_sizes": {
                key: format(value, "f") for key, value in self.effective_sample_sizes.items()
            },
            "posterior_parameters": {
                group: {key: format(value, "f") for key, value in params.items()}
                for group, params in self.posterior_parameters.items()
            },
            "intervals": {
                name: {
                    "level": item.level,
                    "lower": _json_number(item.lower),
                    "upper": _json_number(item.upper),
                    "lower_decimal": format(item.lower, "f") if isinstance(item.lower, Decimal) else None,
                    "upper_decimal": format(item.upper, "f") if isinstance(item.upper, Decimal) else None,
                    "posterior_alpha": format(item.alpha, "f"),
                    "posterior_beta": format(item.beta, "f"),
                }
                for name, item in self.intervals.items()
            },
        }


def _json_number(value: float | Decimal) -> Any:
    if isinstance(value, Decimal):
        try:
            return float(value)
        except OverflowError:
            return format(value, "f")
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


class BayesFactorTracker:
    """Fixed-state streaming tracker for two binary evidence groups."""

    def __init__(
        self,
        prior_scale: Any = 1,
        *,
        prior: PriorSpec | None = None,
        prior_alpha: Any = None,
        prior_beta: Any = None,
        prior_mean: Any = 0.5,
        credible_level: float = 0.95,
        state: CountState | None = None,
    ) -> None:
        if not 0.0 < credible_level < 1.0:
            raise ValueError("credible_level must lie strictly between 0 and 1")
        self.prior = prior or PriorSpec.create(
            prior_scale,
            prior_alpha=prior_alpha,
            prior_beta=prior_beta,
            prior_mean=prior_mean,
        )
        self.credible_level = credible_level
        self.state = state or CountState()

    def update(self, group: Any, outcome: Any) -> None:
        """Update one observation using supported group/outcome representations."""

        index = normalize_group(group)
        binary = normalize_outcome(outcome)
        self.state.add_binary(index, binary)

    def update_a(self, success: bool | int) -> None:
        self.state.add_binary(0, normalize_outcome(success))

    def update_b(self, success: bool | int) -> None:
        self.state.add_binary(1, normalize_outcome(success))

    def update_index(self, group_index: int, success: bool | int) -> None:
        """Fast canonical 0/1 group path used by benchmarks."""
        self.state.add_binary(group_index, int(bool(success)))

    def update_many(self, records: Iterable[Any]) -> int:
        """Apply a batch of records and return the number of observed units."""
        return apply_many(self.state, records)

    def add_shard(self, shard: ShardSummary | CountState) -> None:
        if isinstance(shard, ShardSummary):
            self.state.add_state(shard.to_state())
        else:
            self.state.add_state(shard)

    def summary(self, shard_id: str | None = None) -> ShardSummary:
        return self.state.summary(shard_id)

    def result(self) -> BayesFactorReport:
        state = self.state
        prior = self.prior

        precision = precision_for_arguments((
            Decimal(state.a_success),
            Decimal(state.a_failure),
            Decimal(state.b_success),
            Decimal(state.b_failure),
            prior.alpha,
            prior.beta,
        ))
        exact_log_bf = log_bayes_factor_exact(
            state.a_success,
            state.a_failure,
            state.b_success,
            state.b_failure,
            prior,
            precision=precision,
        )
        direction_code, direction, exact_log_bf = _resolve_direction(
            exact_log_bf,
            state,
            prior,
            precision,
        )
        float_log_bf = _float_from_decimal_log(exact_log_bf, direction_code)

        bayes_factor: float | None
        if abs(float_log_bf) <= 709.782712893384:
            import math
            bayes_factor = math.exp(float_log_bf)
        else:
            bayes_factor = None

        posterior = {
            "A": {
                "alpha": Decimal(state.a_success) + prior.alpha,
                "beta": Decimal(state.a_failure) + prior.beta,
            },
            "B": {
                "alpha": Decimal(state.b_success) + prior.alpha,
                "beta": Decimal(state.b_failure) + prior.beta,
            },
            "common": {
                "alpha": Decimal(state.total_success) + prior.alpha,
                "beta": Decimal(state.total_failure) + prior.beta,
            },
        }
        ess = {
            "A": Decimal(state.a_trials) + prior.total_concentration,
            "B": Decimal(state.b_trials) + prior.total_concentration,
            "common": Decimal(state.total_trials) + prior.total_concentration,
        }

        intervals: dict[str, IntervalReport] = {}
        for name in ("A", "B", "common"):
            params = posterior[name]
            interval = beta_interval(params["alpha"], params["beta"], self.credible_level)
            intervals[name] = IntervalReport(
                level=self.credible_level,
                lower=interval["lower"],
                upper=interval["upper"],
                alpha=params["alpha"],
                beta=params["beta"],
            )

        return BayesFactorReport(
            counts=state.snapshot(),
            prior=prior,
            credible_level=self.credible_level,
            log_evidence_difference=float_log_bf,
            log_evidence_difference_decimal=exact_log_bf,
            direction=direction,
            direction_code=direction_code,
            bayes_factor=bayes_factor,
            effective_sample_sizes=ess,
            posterior_parameters=posterior,
            intervals=intervals,
            missing_updates=state.missing,
            evidence_updates=state.updates,
        )


def _float_from_decimal_log(value: Decimal, direction_code: int) -> float:
    if direction_code == 0:
        return 0.0
    try:
        result = float(value)
        if math_isfinite(result):
            return result
    except OverflowError:
        pass
    return math_inf_copysign(value)


def _resolve_direction(
    value: Decimal,
    state: CountState,
    prior: PriorSpec,
    precision: int,
) -> tuple[int, str, Decimal]:
    """Return a stable sign while preserving genuine sub-1e-200 evidence.

    Decimal arithmetic uses finite precision.  A residual at the rounding floor
    of an algebraically zero comparison is recomputed at higher precision.  A
    real extreme-scale result such as ``1e-298`` remains far above that floor
    when the argument exponents require a high precision setting.
    """

    if value == 0:
        return 0, DIRECTION_TIE, Decimal(0)

    rounding_floor = Decimal(10) ** (-precision + 24)
    if abs(value) > rounding_floor:
        code = 1 if value > 0 else -1
        label = DIRECTION_FAVOR_SEPARATE if code == 1 else DIRECTION_FAVOR_COMMON
        return code, label, value

    high_precision = min(4000, max(precision * 2, precision + 500))
    high_value = log_bayes_factor_exact(
        state.a_success,
        state.a_failure,
        state.b_success,
        state.b_failure,
        prior,
        precision=high_precision,
    )
    high_floor = Decimal(10) ** (-high_precision + 24)
    if high_value == 0 or abs(high_value) <= high_floor:
        return 0, DIRECTION_TIE, Decimal(0)

    code = 1 if high_value > 0 else -1
    label = DIRECTION_FAVOR_SEPARATE if code == 1 else DIRECTION_FAVOR_COMMON
    return code, label, high_value


def math_isfinite(value: float) -> bool:
    import math
    return math.isfinite(value)


def math_inf_copysign(value: Decimal) -> float:
    import math
    return math.inf if value > 0 else -math.inf
