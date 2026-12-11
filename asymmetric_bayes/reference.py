"""Independent high-precision reference for differential acceptance."""

from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import Decimal, localcontext
from typing import Any, Sequence


DEFAULT_REFERENCE_COSTS = ((0, 3), (7, 0))


def fixed_order_dataset(n: int = 24_000, seed: int = 20261211) -> list[Any]:
    """Build the deterministic fixed-order stream used by acceptance."""
    state = seed & 0xFFFFFFFF
    records: list[Any] = []
    for index in range(n):
        if index % 997 == 0:
            records.append(None)
        elif index % 1231 == 0:
            records.append({"missing": True, "reason": "observation_unavailable"})
        else:
            state = (1664525 * state + 1013904223) & 0xFFFFFFFF
            bounded = (state % 20_001) - 10_000
            llr = bounded / 10_000.0
            records.append(f"{llr:.6f}")
    return records


def decimal_prior_log_odds(prior: Any = Decimal("0.5"), *, precision: int = 160) -> Decimal:
    if isinstance(prior, Decimal):
        probability = prior
    else:
        probability = Decimal(str(prior).strip())
    with localcontext() as context:
        context.prec = precision
        if probability < 0 or probability > 1:
            raise ValueError("prior probability must be in [0, 1]")
        if probability == 0:
            return Decimal("-Infinity")
        if probability == 1:
            return Decimal("Infinity")
        return (probability / (Decimal(1) - probability)).ln()


def _decimal(value: Any) -> Decimal:
    if isinstance(value, Decimal):
        return value
    if isinstance(value, str):
        return Decimal(value.strip())
    return Decimal(str(value))


@dataclass(frozen=True, slots=True)
class ReferenceDecision:
    action_index: int
    action: str
    expected_cost: float
    expected_costs: tuple[float, float]
    posterior_h0: float
    posterior_h1: float
    log_odds: float
    posterior_threshold: float | None
    switch_log_odds: float | None
    evidence_log_odds: float | None
    tie: bool
    expected_cost_decimal: str
    expected_costs_decimal: tuple[str, str]
    status: str = "ok"

    def to_dict(self) -> dict[str, Any]:
        return {
            "action_index": self.action_index,
            "action": self.action,
            "expected_cost": self.expected_cost,
            "expected_costs": list(self.expected_costs),
            "posterior_h0": self.posterior_h0,
            "posterior_h1": self.posterior_h1,
            "log_odds": self.log_odds,
            "posterior_threshold": self.posterior_threshold,
            "switch_log_odds": self.switch_log_odds,
            "evidence_log_odds": self.evidence_log_odds,
            "tie": self.tie,
            "expected_cost_decimal": self.expected_cost_decimal,
            "expected_costs_decimal": list(self.expected_costs_decimal),
            "status": self.status,
        }


class DecimalDecisionReference:
    """Decimal oracle using explicit sums and exact expected-cost comparison."""

    def __init__(self, precision: int = 100) -> None:
        self.precision = precision

    def evaluate(
        self,
        llrs: Sequence[Any] = (),
        *,
        costs: Sequence[Sequence[Any]] = DEFAULT_REFERENCE_COSTS,
        prior: Any = "0.5",
        prior_log_odds: Any | None = None,
        actions: Sequence[str] = ("decide_h0", "decide_h1"),
        tie_order: Sequence[str] = ("decide_h0", "decide_h1"),
    ) -> ReferenceDecision:
        with localcontext() as context:
            context.prec = self.precision
            cost = [[_decimal(costs[row][column]) for column in range(2)] for row in range(2)]
            if prior_log_odds is not None:
                prior_z = _decimal(prior_log_odds)
            else:
                prior_z = decimal_prior_log_odds(
                    prior, precision=max(self.precision, 160)
                )

            evidence_total = Decimal(0)
            for llr in llrs:
                evidence_total += _decimal(llr)
            z = prior_z + evidence_total

            if z.is_infinite():
                if z > 0:
                    p_h0, p_h1 = Decimal(0), Decimal(1)
                else:
                    p_h0, p_h1 = Decimal(1), Decimal(0)
            elif z >= 0:
                negative = (-z).exp()
                denominator = Decimal(1) + negative
                p_h1 = Decimal(1) / denominator
                p_h0 = negative / denominator
            else:
                positive = z.exp()
                denominator = Decimal(1) + positive
                p_h0 = Decimal(1) / denominator
                p_h1 = positive / denominator

            expected = [
                p_h0 * cost[0][0] + p_h1 * cost[0][1],
                p_h0 * cost[1][0] + p_h1 * cost[1][1],
            ]

            d0 = cost[1][0] - cost[0][0]
            d1 = cost[0][1] - cost[1][1]
            denominator = d0 + d1
            tau = d0 / denominator if denominator != 0 else None
            status = "internal"
            if d0 == 0 and d1 == 0:
                switch_z = None
                status = "identical_action_costs"
            elif d0 == 0:
                switch_z = None
                status = "posterior_zero_boundary"
            elif d1 == 0:
                switch_z = None
                status = "posterior_one_boundary"
            elif (d0 > 0) == (d1 > 0):
                switch_z = (d0 / d1).ln()
                if d0 < 0:
                    status = "internal_reversed_differentials"
            else:
                switch_z = None
                status = "no_internal_crossing"

            tie_rank = {label: index for index, label in enumerate(tie_order)}
            tie_index = min(range(2), key=lambda index: tie_rank[actions[index]])
            is_tie = False
            if switch_z is not None and z == switch_z:
                action_index = tie_index
                is_tie = True
            else:
                best = min(expected)
                tied = [index for index, value in enumerate(expected) if value == best]
                if len(tied) > 1:
                    action_index = tie_index
                    is_tie = True
                else:
                    action_index = tied[0]

            evidence_z = z - prior_z
            return ReferenceDecision(
                action_index=action_index,
                action=str(actions[action_index]),
                expected_cost=float(expected[action_index]),
                expected_costs=(float(expected[0]), float(expected[1])),
                posterior_h0=float(p_h0),
                posterior_h1=float(p_h1),
                log_odds=float(z),
                posterior_threshold=(
                    float(tau) if tau is not None and tau.is_finite() else None
                ),
                switch_log_odds=float(switch_z) if switch_z is not None else None,
                evidence_log_odds=float(evidence_z),
                tie=is_tie,
                expected_cost_decimal=format(expected[action_index], "f"),
                expected_costs_decimal=(
                    format(expected[0], "f"),
                    format(expected[1], "f"),
                ),
                status=status,
            )


def crossing_index(
    llrs: Sequence[Any],
    *,
    costs: Sequence[Sequence[Any]] = DEFAULT_REFERENCE_COSTS,
    prior: Any = "0.5",
) -> int | None:
    """Return the zero-based record index whose update changes the action."""
    reference = DecimalDecisionReference()
    for index in range(1, len(llrs) + 1):
        before = reference.evaluate(llrs[: index - 1], costs=costs, prior=prior)
        after = reference.evaluate(llrs[:index], costs=costs, prior=prior)
        if before.action_index != after.action_index:
            return index - 1
    return None


def float_close(
    actual: float,
    expected: float,
    *,
    rel_tol: float = 1e-11,
    abs_tol: float = 1e-300,
) -> bool:
    if math.isnan(actual) or math.isnan(expected):
        return False
    if actual == expected:
        return True
    return math.isclose(actual, expected, rel_tol=rel_tol, abs_tol=abs_tol)
