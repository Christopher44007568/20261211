"""Fixed-state Bayesian evidence accumulation and asymmetric decisions."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal, localcontext
from typing import Any, Hashable

from .costs import DEFAULT_ACTIONS, BinaryCosts, SwitchPoint
from .errors import DuplicateShardError, InvalidEvidenceError
from .evidence import parse_evidence


DEFAULT_COST_MATRIX = ((0.0, 3.0), (7.0, 0.0))


def _decimal_prior_log_odds(value: Decimal) -> float:
    if not value.is_finite():
        raise InvalidEvidenceError("prior probability must be finite")
    if value < 0 or value > 1:
        raise InvalidEvidenceError("prior probability must be in [0, 1]")
    if value == 0:
        return -math.inf
    if value == 1:
        return math.inf

    digits = len(value.as_tuple().digits)
    exponent = value.as_tuple().exponent
    precision = max(100, digits + abs(exponent) + 40)
    with localcontext() as context:
        context.prec = min(4000, precision)
        complement = Decimal(1) - value
        ratio = value / complement
        return float(ratio.ln())


def _log_weight_ratio(h0_weight: Any, h1_weight: Any) -> float:
    if isinstance(h0_weight, (int, Decimal)) and not isinstance(h0_weight, bool):
        first = Decimal(h0_weight)
    else:
        first = Decimal(str(h0_weight))
    if isinstance(h1_weight, (int, Decimal)) and not isinstance(h1_weight, bool):
        second = Decimal(h1_weight)
    else:
        second = Decimal(str(h1_weight))
    if not first.is_finite() or not second.is_finite() or first < 0 or second < 0:
        raise InvalidEvidenceError("prior weights must be finite and non-negative")
    if first == 0 and second == 0:
        raise InvalidEvidenceError("prior weights cannot both be zero")
    if first == 0:
        return math.inf
    if second == 0:
        return -math.inf
    with localcontext() as context:
        context.prec = 160
        return float((second / first).ln())


def resolve_prior_log_odds(
    prior: Any = 0.5,
    prior_odds: Any = None,
    prior_log_odds: float | None = None,
) -> float:
    """Resolve probability, odds, weights, or direct log odds.

    Decimal strings and integer weight pairs preserve extreme priors instead
    of clipping them to a fixed probability floor.
    """
    if prior_log_odds is not None:
        result = float(prior_log_odds)
        if math.isnan(result):
            raise InvalidEvidenceError("prior log odds must not be NaN")
        return result

    if prior_odds is not None:
        if isinstance(prior_odds, Sequence) and not isinstance(prior_odds, (str, bytes)):
            values = list(prior_odds)
            if len(values) != 2:
                raise InvalidEvidenceError("prior_odds pair must be (H0 weight, H1 weight)")
            return _log_weight_ratio(values[0], values[1])
        odds = float(prior_odds)
        if math.isnan(odds) or odds < 0:
            raise InvalidEvidenceError("prior odds must be non-negative")
        if odds == math.inf:
            return math.inf
        if odds == 0.0:
            return -math.inf
        with localcontext() as context:
            context.prec = 160
            return float(Decimal(str(odds)).ln())

    if isinstance(prior, Mapping):
        lowered = {str(key).lower(): value for key, value in prior.items()}
        if "h0" in lowered and "h1" in lowered:
            return _log_weight_ratio(lowered["h0"], lowered["h1"])
        weights = lowered.get("weights")
        if isinstance(weights, Sequence) and not isinstance(weights, (str, bytes)):
            values = list(weights)
            if len(values) != 2:
                raise InvalidEvidenceError("prior weights must contain H0 and H1")
            return _log_weight_ratio(values[0], values[1])

    if isinstance(prior, str):
        try:
            return _decimal_prior_log_odds(Decimal(prior.strip()))
        except Exception as exc:
            if isinstance(exc, InvalidEvidenceError):
                raise
            raise InvalidEvidenceError(f"invalid prior probability: {prior!r}") from exc
    if isinstance(prior, Decimal):
        return _decimal_prior_log_odds(prior)

    probability = float(prior)
    if math.isnan(probability):
        raise InvalidEvidenceError("prior probability must not be NaN")
    if probability < 0.0 or probability > 1.0:
        raise InvalidEvidenceError("prior probability must be in [0, 1]")
    if probability == 0.0:
        return -math.inf
    if probability == 1.0:
        return math.inf
    return _decimal_prior_log_odds(Decimal(str(probability)))


@dataclass(frozen=True, slots=True)
class ShardSummary:
    """A fixed-size additive summary of one evidence shard."""

    log_odds_delta: float
    evidence_count: int
    missing_count: int = 0
    duplicate_count: int = 0
    shard_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "log_odds_delta": self.log_odds_delta,
            "evidence_count": self.evidence_count,
            "missing_count": self.missing_count,
            "duplicate_count": self.duplicate_count,
            "shard_id": self.shard_id,
        }


class EvidenceAccumulator:
    """Fixed-state sum of evidence log-likelihood ratios.

    The accumulated value uses compensated floating-point addition.  No
    evidence values are retained.  When explicit evidence IDs are enabled,
    a first-seen identity ledger is the only history kept; it makes replay of
    the same evidence idempotent.  ``update_llrs`` retains no identifiers.
    """

    __slots__ = (
        "log_odds",
        "compensation",
        "evidence_count",
        "missing_count",
        "duplicate_count",
        "records_seen",
        "deduplicate_ids",
        "_seen_ids",
    )

    def __init__(self, *, deduplicate_ids: bool = True) -> None:
        self.log_odds = 0.0
        self.compensation = 0.0
        self.evidence_count = 0
        self.missing_count = 0
        self.duplicate_count = 0
        self.records_seen = 0
        self.deduplicate_ids = bool(deduplicate_ids)
        self._seen_ids: set[Hashable] | None = set() if self.deduplicate_ids else None

    def _add_llr(self, llr: float) -> None:
        if math.isinf(llr) or math.isinf(self.log_odds):
            if math.isinf(llr):
                self.log_odds = llr
            self.compensation = 0.0
            return
        adjusted = llr - self.compensation
        updated = self.log_odds + adjusted
        self.compensation = (updated - self.log_odds) - adjusted
        self.log_odds = updated

    def update_llr(self, llr: float) -> bool:
        """Apply one scalar LLR using the tight fixed-state path."""
        try:
            value = float(llr)
        except (TypeError, ValueError, OverflowError) as exc:
            raise InvalidEvidenceError("log-likelihood ratio must be numeric") from exc
        if math.isnan(value):
            raise InvalidEvidenceError("log-likelihood ratio must not be NaN")
        if math.isinf(value):
            self.log_odds = value
            self.compensation = 0.0
        elif math.isinf(self.log_odds):
            self.compensation = 0.0
        else:
            adjusted = value - self.compensation
            updated = self.log_odds + adjusted
            self.compensation = (updated - self.log_odds) - adjusted
            self.log_odds = updated
        self.records_seen += 1
        self.evidence_count += 1
        return True

    def update(self, record: Any) -> bool:
        """Apply one record.  Return whether it contributed evidence."""
        if isinstance(record, (int, float)) and not isinstance(record, bool):
            return self.update_llr(record)

        llr, evidence_id, is_missing = parse_evidence(record)
        self.records_seen += 1
        if is_missing:
            self.missing_count += 1
            return False

        if evidence_id is not None and self._seen_ids is not None:
            if evidence_id in self._seen_ids:
                self.duplicate_count += 1
                return False
            self._seen_ids.add(evidence_id)

        self._add_llr(llr)
        self.evidence_count += 1
        return True

    def _try_numeric_batch(self, records: Sequence[Any]) -> int | None:
        try:
            batch = math.fsum(records)
        except (TypeError, ValueError, OverflowError):
            return None
        if math.isnan(batch):
            raise InvalidEvidenceError("log-likelihood ratio must not be NaN")
        self._add_llr(batch)
        count = len(records)
        self.records_seen += count
        self.evidence_count += count
        return count

    def update_many(self, records: Iterable[Any]) -> int:
        if isinstance(records, (list, tuple)):
            accepted = self._try_numeric_batch(records)
            if accepted is not None:
                return accepted

        accepted = 0
        update = self.update
        for record in records:
            if update(record):
                accepted += 1
        return accepted

    def update_llrs(self, llrs: Iterable[float]) -> int:
        """Apply a canonical scalar-LLR stream without retaining values."""
        if isinstance(llrs, (list, tuple)):
            accepted = self._try_numeric_batch(llrs)
            if accepted is not None:
                return accepted

        total = self.log_odds
        compensation = self.compensation
        count = self.evidence_count
        records_seen = self.records_seen
        accepted = 0
        for llr in llrs:
            try:
                value = float(llr)
            except (TypeError, ValueError, OverflowError) as exc:
                raise InvalidEvidenceError("log-likelihood ratio must be numeric") from exc
            if value != value:
                raise InvalidEvidenceError("log-likelihood ratio must not be NaN")
            if math.isinf(value):
                total = value
                compensation = 0.0
            elif math.isinf(total):
                compensation = 0.0
            else:
                adjusted = value - compensation
                updated = total + adjusted
                compensation = (updated - total) - adjusted
                total = updated
            count += 1
            accepted += 1
        self.log_odds = total
        self.compensation = compensation
        self.evidence_count = count
        self.records_seen = records_seen + accepted
        return accepted

    def merge_summary(self, summary: ShardSummary) -> None:
        if math.isnan(summary.log_odds_delta):
            raise InvalidEvidenceError("shard log_odds_delta must not be NaN")
        if summary.evidence_count < 0 or summary.missing_count < 0 or summary.duplicate_count < 0:
            raise InvalidEvidenceError("shard counts must be non-negative")
        self._add_llr(summary.log_odds_delta)
        self.evidence_count += summary.evidence_count
        self.missing_count += summary.missing_count
        self.duplicate_count += summary.duplicate_count
        self.records_seen += summary.evidence_count + summary.missing_count

    def summary(self, shard_id: str | None = None) -> ShardSummary:
        return ShardSummary(
            log_odds_delta=self.log_odds,
            evidence_count=self.evidence_count,
            missing_count=self.missing_count,
            duplicate_count=self.duplicate_count,
            shard_id=shard_id,
        )

    def state_summary(self) -> dict[str, Any]:
        return {
            "log_odds_delta": self.log_odds,
            "compensation": self.compensation,
            "evidence_count": self.evidence_count,
            "missing_count": self.missing_count,
            "duplicate_count": self.duplicate_count,
            "records_seen": self.records_seen,
            "deduplicate_evidence_ids": self.deduplicate_ids,
            "seen_evidence_id_count": len(self._seen_ids) if self._seen_ids is not None else 0,
            "history_retained": False,
        }


@dataclass(frozen=True, slots=True)
class DecisionResult:
    action_index: int
    action: str
    expected_cost: float
    expected_costs: list[float] = field(default_factory=list)
    posterior_h0: float = 0.5
    posterior_h1: float = 0.5
    log_odds: float = 0.0
    tie: bool = False
    tie_order: list[str] = field(default_factory=list)
    switch: SwitchPoint | None = None
    evidence_count: int = 0
    missing_count: int = 0
    duplicate_count: int = 0
    records_seen: int = 0
    status: str = "ok"

    @property
    def switch_point(self) -> SwitchPoint | None:
        """Alias for callers that name the boundary ``switch_point``."""
        return self.switch

    def to_dict(self) -> dict[str, Any]:
        return {
            "action_index": self.action_index,
            "action": self.action,
            "expected_cost": self.expected_cost,
            "expected_costs": self.expected_costs,
            "posterior_h0": self.posterior_h0,
            "posterior_h1": self.posterior_h1,
            "log_odds": self.log_odds,
            "tie": self.tie,
            "tie_order": self.tie_order,
            "switch_point": self.switch.to_dict() if self.switch is not None else None,
            "counts": {
                "evidence": self.evidence_count,
                "missing": self.missing_count,
                "duplicate": self.duplicate_count,
                "records_seen": self.records_seen,
            },
            "status": self.status,
        }


class AsymmetricBayesianDecision:
    """A fixed-state two-hypothesis asymmetric-cost Bayesian decision maker."""

    def __init__(
        self,
        costs: Any = DEFAULT_COST_MATRIX,
        *,
        prior: Any = 0.5,
        prior_odds: Any = None,
        prior_log_odds: float | None = None,
        actions: Sequence[str] = DEFAULT_ACTIONS,
        tie_order: Sequence[str] | None = None,
        deduplicate_evidence_ids: bool = True,
    ) -> None:
        if isinstance(costs, BinaryCosts):
            if tie_order is not None and tuple(tie_order) != costs.tie_order:
                self.costs = BinaryCosts(costs.costs, actions=costs.actions, tie_order=tie_order)
            else:
                self.costs = costs
        else:
            self.costs = BinaryCosts(costs, actions=actions, tie_order=tie_order)
        self.prior_log_odds = resolve_prior_log_odds(
            prior=prior,
            prior_odds=prior_odds,
            prior_log_odds=prior_log_odds,
        )
        self.evidence = EvidenceAccumulator(
            deduplicate_ids=deduplicate_evidence_ids
        )

    @property
    def log_odds(self) -> float:
        return self.prior_log_odds + self.evidence.log_odds

    @property
    def evidence_count(self) -> int:
        return self.evidence.evidence_count

    @property
    def missing_count(self) -> int:
        return self.evidence.missing_count

    @property
    def duplicate_count(self) -> int:
        return self.evidence.duplicate_count

    @property
    def records_seen(self) -> int:
        return self.evidence.records_seen

    def update(self, record: Any) -> bool:
        return self.evidence.update(record)

    def update_llr(self, llr: float) -> bool:
        return self.evidence.update_llr(llr)

    def update_many(self, records: Iterable[Any]) -> int:
        return self.evidence.update_many(records)

    def update_llrs(self, llrs: Iterable[float]) -> int:
        return self.evidence.update_llrs(llrs)

    def shard_summary(self, shard_id: str | None = None) -> ShardSummary:
        return self.evidence.summary(shard_id)

    def reset(self) -> None:
        self.evidence = EvidenceAccumulator(
            deduplicate_ids=self.evidence.deduplicate_ids
        )

    def state_summary(self) -> dict[str, Any]:
        return {
            "prior_log_odds": self.prior_log_odds,
            "total_log_odds": self.log_odds,
            "costs": self.costs.to_dict(),
            "evidence": self.evidence.state_summary(),
            "state_fixed_size": True,
        }

    def result(self) -> DecisionResult:
        log_odds = self.log_odds
        action_index, is_tie = self.costs.choose_action(log_odds)
        expected_costs = self.costs.expected_costs(log_odds)
        p_h0, p_h1 = self.costs.posterior_weights(log_odds)
        return DecisionResult(
            action_index=action_index,
            action=self.costs.actions[action_index],
            expected_cost=expected_costs[action_index],
            expected_costs=expected_costs,
            posterior_h0=p_h0,
            posterior_h1=p_h1,
            log_odds=log_odds,
            tie=is_tie,
            tie_order=list(self.costs.tie_order),
            switch=self.costs.switch_point(self.prior_log_odds),
            evidence_count=self.evidence.evidence_count,
            missing_count=self.evidence.missing_count,
            duplicate_count=self.evidence.duplicate_count,
            records_seen=self.evidence.records_seen,
        )

    decide = result

    @classmethod
    def from_shards(
        cls,
        shards: Iterable[ShardSummary],
        costs: Any = DEFAULT_COST_MATRIX,
        *,
        prior: Any = 0.5,
        prior_odds: Any = None,
        prior_log_odds: float | None = None,
        actions: Sequence[str] = DEFAULT_ACTIONS,
        tie_order: Sequence[str] | None = None,
        deduplicate_shard_ids: bool = True,
        strict_duplicate_shards: bool = False,
    ) -> "AsymmetricBayesianDecision":
        return merge_shards(
            shards,
            costs=costs,
            prior=prior,
            prior_odds=prior_odds,
            prior_log_odds=prior_log_odds,
            actions=actions,
            tie_order=tie_order,
            deduplicate_shard_ids=deduplicate_shard_ids,
            strict_duplicate_shards=strict_duplicate_shards,
        )


def merge_shards(
    shards: Iterable[ShardSummary],
    costs: Any = DEFAULT_COST_MATRIX,
    *,
    prior: Any = 0.5,
    prior_odds: Any = None,
    prior_log_odds: float | None = None,
    actions: Sequence[str] = DEFAULT_ACTIONS,
    tie_order: Sequence[str] | None = None,
    deduplicate_shard_ids: bool = True,
    strict_duplicate_shards: bool = False,
) -> AsymmetricBayesianDecision:
    """Merge additive shard summaries in an order-independent exact sum."""
    summaries = list(shards)
    seen_ids: set[str] = set()
    unique: list[ShardSummary] = []
    duplicate_shards = 0

    for summary in summaries:
        if not isinstance(summary, ShardSummary):
            raise TypeError("shards must be ShardSummary instances")
        if math.isnan(summary.log_odds_delta):
            raise InvalidEvidenceError("shard log_odds_delta must not be NaN")
        if summary.evidence_count < 0 or summary.missing_count < 0 or summary.duplicate_count < 0:
            raise InvalidEvidenceError("shard counts must be non-negative")
        shard_id = summary.shard_id
        if deduplicate_shard_ids and shard_id is not None:
            if shard_id in seen_ids:
                duplicate_shards += 1
                if strict_duplicate_shards:
                    raise DuplicateShardError(f"duplicate shard identity: {shard_id!r}")
                continue
            seen_ids.add(shard_id)
        unique.append(summary)

    decision = AsymmetricBayesianDecision(
        costs,
        prior=prior,
        prior_odds=prior_odds,
        prior_log_odds=prior_log_odds,
        actions=actions,
        tie_order=tie_order,
        deduplicate_evidence_ids=False,
    )
    if unique:
        try:
            combined = math.fsum(summary.log_odds_delta for summary in unique)
        except ValueError as exc:
            raise InvalidEvidenceError("shard deltas contain both +inf and -inf") from exc
        decision.evidence.log_odds = combined
        decision.evidence.evidence_count = sum(summary.evidence_count for summary in unique)
        decision.evidence.missing_count = sum(summary.missing_count for summary in unique)
        decision.evidence.duplicate_count = (
            sum(summary.duplicate_count for summary in unique) + duplicate_shards
        )
        decision.evidence.records_seen = (
            sum(summary.evidence_count + summary.missing_count for summary in unique)
            + duplicate_shards
        )
    elif duplicate_shards:
        decision.evidence.duplicate_count = duplicate_shards
        decision.evidence.records_seen = duplicate_shards
    decision.evidence.compensation = 0.0
    return decision
