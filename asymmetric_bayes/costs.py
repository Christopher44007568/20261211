"""Asymmetric binary cost matrix, expected costs, and decision boundaries."""

from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import Decimal, localcontext
from typing import Any, Sequence

from .errors import InvalidCostError


DEFAULT_ACTIONS = ("decide_h0", "decide_h1")


def _same_boundary(value: float, boundary: float, alternate: float | None) -> bool:
    """Recognize exact boundaries across equivalent log constructions.

    The primary boundary comes from a decimal log.  The float ``log(a/b)``
    spelling is accepted as the same mathematical point for callers that use
    it explicitly, without accepting the next representable value.
    """
    if value == boundary or (alternate is not None and value == alternate):
        return True
    return False


def _finite_float(value: Any, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise InvalidCostError(f"{name} must be a finite real number") from exc
    if not math.isfinite(result):
        raise InvalidCostError(f"{name} must be finite; got {value!r}")
    return result


@dataclass(frozen=True, slots=True)
class SwitchPoint:
    """The action boundary in posterior and cumulative-evidence coordinates.

    ``posterior_log_odds`` is ``log(P(H1) / P(H0))``.  Subtracting the prior
    log odds gives ``evidence_log_odds``, the cumulative evidence LLR needed
    to reach the boundary.
    """

    posterior_h1: float | None
    posterior_log_odds: float | None
    evidence_log_odds: float | None
    evidence_likelihood_ratio: float | None
    below_action: str | None
    above_action: str | None
    tie_action: str
    status: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "posterior_h1": self.posterior_h1,
            "posterior_log_odds": self.posterior_log_odds,
            "evidence_log_odds": self.evidence_log_odds,
            "evidence_likelihood_ratio": self.evidence_likelihood_ratio,
            "below_action": self.below_action,
            "above_action": self.above_action,
            "tie_action": self.tie_action,
            "status": self.status,
        }


class BinaryCosts:
    """Two actions over two hypotheses with a complete ``2 x 2`` cost matrix.

    Layout::

                  H0          H1
        A0      C[0][0]     C[0][1]
        A1      C[1][0]     C[1][1]

    All four entries are retained.  Correct-action costs, reversed error
    costs, dominated actions, and constant cost differences are supported.
    """

    def __init__(
        self,
        costs: Sequence[Sequence[Any]],
        actions: Sequence[str] = DEFAULT_ACTIONS,
        tie_order: Sequence[str] | None = None,
    ) -> None:
        try:
            rows = [list(row) for row in costs]
        except TypeError as exc:
            raise InvalidCostError("costs must be a 2x2 matrix") from exc
        if len(rows) != 2 or any(len(row) != 2 for row in rows):
            raise InvalidCostError("this decision contract requires a 2x2 cost matrix")

        self.costs = [
            [_finite_float(rows[0][0], "C[0][0]"), _finite_float(rows[0][1], "C[0][1]")],
            [_finite_float(rows[1][0], "C[1][0]"), _finite_float(rows[1][1], "C[1][1]")],
        ]
        self.actions = tuple(str(action) for action in actions)
        if len(self.actions) != 2 or len(set(self.actions)) != 2:
            raise InvalidCostError("actions must contain two distinct labels")

        ordered = self.actions if tie_order is None else tuple(str(label) for label in tie_order)
        if len(ordered) != 2 or set(ordered) != set(self.actions):
            raise InvalidCostError("tie_order must be a permutation of actions")
        self.tie_order = ordered
        self._tie_rank = {label: index for index, label in enumerate(self.tie_order)}

        c00, c01 = self.costs[0]
        c10, c11 = self.costs[1]
        # Extra expected cost of A1 rather than A0 under H0/H1.
        self.d0 = c10 - c00
        self.d1 = c01 - c11
        self._alternate_switch_log_odds: float | None = None
        with localcontext() as context:
            context.prec = 100
            decimal_costs = [
                [Decimal(repr(value)) for value in row] for row in self.costs
            ]
            self._d0_decimal = decimal_costs[1][0] - decimal_costs[0][0]
            self._d1_decimal = decimal_costs[0][1] - decimal_costs[1][1]
        self._switch_log_odds: float | None = None
        self._tau: float | None = None
        self._boundary_kind = ""
        self._analyze_boundary()

    def _analyze_boundary(self) -> None:
        d0, d1 = self._d0_decimal, self._d1_decimal
        if d0 == 0 and d1 == 0:
            self._boundary_kind = "identical_action_costs"
            return

        if d0 == 0:
            self._tau = 0.0
        elif d1 == 0:
            self._tau = 1.0
        elif (d0 > 0) == (d1 > 0):
            denominator = d0 + d1
            if denominator != 0:
                with localcontext() as context:
                    context.prec = 100
                    tau = float(d0 / denominator)
            else:
                tau = 0.0
            if math.isfinite(tau) and 0.0 <= tau <= 1.0:
                self._tau = tau

        if d0 == 0:
            self._switch_log_odds = -math.inf
            self._boundary_kind = "posterior_zero_boundary"
        elif d1 == 0:
            self._switch_log_odds = math.inf
            self._boundary_kind = "posterior_one_boundary"
        elif (d0 > 0) == (d1 > 0):
            with localcontext() as context:
                context.prec = 100
                self._switch_log_odds = float((d0 / d1).ln())
            ratio = self.d0 / self.d1
            if math.isfinite(ratio) and ratio > 0.0:
                self._alternate_switch_log_odds = math.log(ratio)
            if d0 > 0:
                self._boundary_kind = "internal"
            else:
                self._boundary_kind = "internal_reversed_differentials"
        else:
            # Both endpoints have the same preferred action.
            self._boundary_kind = "no_internal_crossing"

    @property
    def switch_log_odds(self) -> float | None:
        return self._switch_log_odds

    @property
    def posterior_threshold(self) -> float | None:
        return self._tau

    def posterior_weights(self, log_odds: float) -> tuple[float, float]:
        """Return stable ``(P(H0), P(H1))`` without clipping finite priors."""
        if math.isnan(log_odds):
            raise InvalidCostError("posterior log odds must not be NaN")
        if log_odds == math.inf:
            return 0.0, 1.0
        if log_odds == -math.inf:
            return 1.0, 0.0
        if log_odds >= 0.0:
            negative_exponent = math.exp(-log_odds)
            denominator = 1.0 + negative_exponent
            return negative_exponent / denominator, 1.0 / denominator
        positive_exponent = math.exp(log_odds)
        denominator = 1.0 + positive_exponent
        return 1.0 / denominator, positive_exponent / denominator

    def expected_costs(self, log_odds: float) -> list[float]:
        p_h0, p_h1 = self.posterior_weights(log_odds)
        c00, c01 = self.costs[0]
        c10, c11 = self.costs[1]
        return [
            math.fsum((p_h0 * c00, p_h1 * c01)),
            math.fsum((p_h0 * c10, p_h1 * c11)),
        ]

    def tie_action_index(self) -> int:
        return min(range(2), key=lambda index: self._tie_rank[self.actions[index]])

    def choose_action(self, log_odds: float) -> tuple[int, bool]:
        """Return ``(action_index, is_exact_tie)`` for posterior log odds.

        Exact boundary equality is resolved by ``tie_order``.  Elsewhere the
        sign of the expected-cost difference is used directly, avoiding an
        incorrect "tie" when two tiny expected costs underflow to zero.
        """
        tie_index = self.tie_action_index()
        kind = self._boundary_kind
        boundary = self._switch_log_odds

        if kind == "identical_action_costs":
            return tie_index, True

        if kind in {"internal", "internal_reversed_differentials"}:
            assert boundary is not None
            if _same_boundary(log_odds, boundary, self._alternate_switch_log_odds):
                return tie_index, True
            if kind == "internal":
                return (0 if log_odds < boundary else 1), False
            return (1 if log_odds < boundary else 0), False

        if kind == "posterior_zero_boundary":
            # E1 - E0 = -p(H1) * d1.  At p(H1) == 0 both actions tie.
            if log_odds == -math.inf:
                return tie_index, True
            return (1 if self.d1 > 0.0 else 0), False

        if kind == "posterior_one_boundary":
            # E1 - E0 = d0 * (1 - p(H1)).
            if log_odds == math.inf:
                return tie_index, True
            return (0 if self.d0 > 0.0 else 1), False

        if kind == "no_internal_crossing":
            return (1 if self.d0 < 0.0 else 0), False

        # Defensive fallback for future boundary kinds.
        costs = self.expected_costs(log_odds)
        best_cost = min(costs)
        tied = [index for index, cost in enumerate(costs) if cost == best_cost]
        if len(tied) > 1:
            return tie_index, True
        return tied[0], False

    def switch_point(self, prior_log_odds: float = 0.0) -> SwitchPoint:
        kind = self._boundary_kind
        tie_label = self.actions[self.tie_action_index()]

        if kind == "identical_action_costs":
            return SwitchPoint(
                posterior_h1=None,
                posterior_log_odds=None,
                evidence_log_odds=None,
                evidence_likelihood_ratio=None,
                below_action=None,
                above_action=None,
                tie_action=tie_label,
                status=kind,
            )

        if kind == "no_internal_crossing":
            action = self.actions[1 if self.d0 < 0.0 else 0]
            return SwitchPoint(
                posterior_h1=None,
                posterior_log_odds=None,
                evidence_log_odds=None,
                evidence_likelihood_ratio=None,
                below_action=action,
                above_action=action,
                tie_action=tie_label,
                status=kind,
            )

        boundary = self._switch_log_odds
        if kind == "internal_reversed_differentials":
            below, above = self.actions[1], self.actions[0]
        elif kind == "posterior_zero_boundary":
            below = tie_label
            above = self.actions[1 if self.d1 > 0.0 else 0]
        elif kind == "posterior_one_boundary":
            below = self.actions[0 if self.d0 > 0.0 else 1]
            above = tie_label
        else:
            below, above = self.actions[0], self.actions[1]

        evidence_z: float | None
        evidence_lr: float | None
        if boundary is None:
            evidence_z = None
            evidence_lr = None
        else:
            evidence_z = boundary - prior_log_odds
            if not math.isfinite(evidence_z):
                evidence_lr = None
            else:
                try:
                    evidence_lr = math.exp(evidence_z)
                except OverflowError:
                    evidence_lr = None
                if evidence_lr == 0.0:
                    evidence_lr = 0.0

        return SwitchPoint(
            posterior_h1=self._tau,
            posterior_log_odds=boundary if boundary is not None and math.isfinite(boundary) else None,
            evidence_log_odds=evidence_z if evidence_z is not None and math.isfinite(evidence_z) else None,
            evidence_likelihood_ratio=evidence_lr,
            below_action=below,
            above_action=above,
            tie_action=tie_label,
            status=kind,
        )

    def transform(
        self,
        *,
        scale: float = 1.0,
        offset: float = 0.0,
        state_offsets: Sequence[float] | None = None,
        tie_order: Sequence[str] | None = None,
    ) -> "BinaryCosts":
        """Apply ``scale*C + offset + state_offset[h]`` with positive scale.

        The action argmin is invariant because every action receives the same
        posterior-weighted additive term.
        """
        scale_value = _finite_float(scale, "scale")
        offset_value = _finite_float(offset, "offset")
        if scale_value <= 0.0:
            raise InvalidCostError("action-preserving cost transform requires scale > 0")
        if state_offsets is None:
            offsets = (0.0, 0.0)
        else:
            values = list(state_offsets)
            if len(values) != 2:
                raise InvalidCostError("state_offsets must contain H0 and H1 offsets")
            offsets = tuple(_finite_float(value, "state_offset") for value in values)

        transformed = [
            [
                scale_value * self.costs[row][column] + offset_value + offsets[column]
                for column in range(2)
            ]
            for row in range(2)
        ]
        return BinaryCosts(
            transformed,
            actions=self.actions,
            tie_order=tie_order if tie_order is not None else self.tie_order,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "actions": list(self.actions),
            "tie_order": list(self.tie_order),
            "costs": self.costs,
            "d0_extra_action1_under_h0": self.d0,
            "d1_extra_action0_under_h1": self.d1,
            "posterior_threshold": self._tau,
            "switch_log_odds": (
                self._switch_log_odds
                if self._switch_log_odds is not None and math.isfinite(self._switch_log_odds)
                else None
            ),
            "boundary_status": self._boundary_kind,
        }
