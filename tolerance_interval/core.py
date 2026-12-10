"""Exact order-statistic tolerance intervals with explicit tie groups.

The default fixed-coverage rule is deterministic and uses only the complete
sorted multiset of distinct values and their multiplicities.  No observation
is removed, no continuous quantile is interpolated, and equal boundary values
are represented by their full rank group.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
from typing import Any, Iterable, Mapping

from .beta import (
    one_sided_lower_rank_confidence,
    two_sided_rank_confidence,
)

__all__ = [
    "ToleranceIntervalError",
    "EmptyToleranceSampleError",
    "RankBoundary",
    "ToleranceResult",
    "ToleranceAccumulator",
    "tolerance_interval",
    "fixed_coverage_ranks",
    "exact_confidence_ranks",
]


class ToleranceIntervalError(ValueError):
    """Base class for invalid tolerance-interval requests."""


class EmptyToleranceSampleError(ToleranceIntervalError):
    """Raised when a caller explicitly requires bounds for an empty sample."""


@dataclass(frozen=True)
class RankBoundary:
    """One selected order-statistic boundary and its complete tie group."""

    value: Any
    target_rank: int
    distinct_index: int
    group_start_rank: int
    group_end_rank: int
    tie_count: int

    def to_dict(self, json_safe: bool = False) -> dict[str, Any]:
        result = asdict(self)
        if json_safe:
            result["value"] = json_value(self.value)
        return result


@dataclass(frozen=True)
class ToleranceResult:
    """Complete result of a tolerance-interval calculation."""

    status: str
    n: int
    distinct_count: int
    coverage_target: float
    rank_rule: str
    lower: Any = None
    upper: Any = None
    lower_boundary: RankBoundary | None = None
    upper_boundary: RankBoundary | None = None
    lower_rank: int | None = None
    upper_rank: int | None = None
    included_count: int = 0
    strict_below_count: int = 0
    strict_above_count: int = 0
    inclusive_coverage: float | None = None
    nominal_rank_coverage: float | None = None
    invalid_count: int = 0
    confidence_target: float | None = None
    achieved_confidence: float | None = None
    feasible: bool = True
    warnings: tuple[str, ...] = field(default_factory=tuple)

    @property
    def bounds(self) -> tuple[Any, Any]:
        if self.status != "ok" or self.lower is None or self.upper is None:
            raise EmptyToleranceSampleError(self.status)
        return self.lower, self.upper

    def require_bounds(self) -> tuple[Any, Any]:
        return self.bounds

    def __iter__(self):
        return iter(self.bounds)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["warnings"] = list(self.warnings)
        data["lower_boundary"] = (
            self.lower_boundary.to_dict(json_safe=True)
            if self.lower_boundary is not None
            else None
        )
        data["upper_boundary"] = (
            self.upper_boundary.to_dict(json_safe=True)
            if self.upper_boundary is not None
            else None
        )
        data["lower"] = json_value(self.lower)
        data["upper"] = json_value(self.upper)
        return data

    def to_json(self, indent: int | None = 2) -> str:
        import json

        return json.dumps(
            self.to_dict(),
            ensure_ascii=False,
            allow_nan=True,
            indent=indent,
            sort_keys=False,
        )


def json_value(value: Any) -> Any:
    """Convert non-JSON-native numeric values without changing ordinary types."""
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, float):
        return value
    return value


def coverage_decimal(coverage: float | int | str | Decimal) -> Decimal:
    """Return an exact decimal interpretation of a coverage target.

    A float is converted through its shortest decimal representation so that
    the common literal ``0.9`` means the decimal target 9/10.  Computed float
    values retain their shortest repr, which is the value Python itself prints.
    """
    if isinstance(coverage, bool):
        raise ToleranceIntervalError("coverage must be a number in (0, 1]")
    if isinstance(coverage, Decimal):
        value = coverage
    elif isinstance(coverage, int):
        value = Decimal(coverage)
    elif isinstance(coverage, float):
        if not math_isfinite(coverage):
            raise ToleranceIntervalError("coverage must be finite")
        value = Decimal(str(coverage))
    elif isinstance(coverage, str):
        try:
            value = Decimal(coverage.strip())
        except Exception as exc:  # InvalidOperation is the expected failure.
            raise ToleranceIntervalError(f"invalid coverage {coverage!r}") from exc
    else:
        try:
            value = Decimal(str(coverage))
        except Exception as exc:
            raise ToleranceIntervalError(f"invalid coverage {coverage!r}") from exc

    if not value.is_finite() or value <= 0 or value > 1:
        raise ToleranceIntervalError("coverage must satisfy 0 < coverage <= 1")
    return value


def math_isfinite(value: float) -> bool:
    import math

    return math.isfinite(value)


def fixed_coverage_ranks(
    n: int,
    coverage: float | int | str | Decimal,
    rule: str = "symmetric_offsets",
) -> tuple[int, int, dict[str, int]]:
    """Return deterministic 1-based lower/upper target ranks for n samples.

    ``symmetric_offsets`` removes the same integer rank offset from both ends:
    ``k = floor((1-p)n/2)`` and ranks ``k+1`` and ``n-k``.  It is conservative
    relative to the target because the retained rank span is at least ``p*n``.

    ``central_count`` retains ``m = ceil(p*n)`` central ranks and assigns the
    odd leftover position to the upper tail.  The assignment is fixed and does
    not depend on input arrival order.
    """
    if not isinstance(n, int) or n <= 0:
        raise ToleranceIntervalError("n must be a positive integer")

    p = coverage_decimal(coverage)
    n_decimal = Decimal(n)

    if rule == "symmetric_offsets":
        offset = (
            (Decimal(1) - p) * n_decimal / Decimal(2)
        ).to_integral_value(rounding=ROUND_FLOOR)
        k = max(0, min(int(offset), (n - 1) // 2))
        lower_rank = k + 1
        upper_rank = n - k
        details = {"tail_offset_each_side": k}
    elif rule == "central_count":
        retained = (p * n_decimal).to_integral_value(
            rounding=ROUND_CEILING
        )
        m = min(n, max(1, int(retained)))
        leftover = n - m
        lower_excluded = leftover // 2
        upper_excluded = leftover - lower_excluded
        lower_rank = lower_excluded + 1
        upper_rank = n - upper_excluded
        details = {
            "retained_rank_count": m,
            "lower_excluded_positions": lower_excluded,
            "upper_excluded_positions": upper_excluded,
        }
    else:
        raise ToleranceIntervalError(
            "rank_rule must be 'symmetric_offsets' or 'central_count'"
        )

    if not (1 <= lower_rank <= upper_rank <= n):
        raise ToleranceIntervalError(
            f"selected ranks {lower_rank}, {upper_rank} are invalid for n={n}"
        )
    return lower_rank, upper_rank, details


def exact_confidence_ranks(
    n: int,
    coverage: float | int | str | Decimal,
    confidence: float,
    side: str = "two-sided",
) -> tuple[int, int, dict[str, Any]]:
    """Select exact distribution-free ranks for a (coverage, confidence) TI.

    The two-sided search chooses the narrowest symmetric order-statistic
    interval whose exact beta/binomial confidence is at least ``confidence``.
    If even the full sample range does not reach the requested confidence,
    the widest ranks are returned with ``feasible=False``.
    """
    if not isinstance(n, int) or n <= 0:
        raise ToleranceIntervalError("n must be a positive integer")
    p = float(coverage_decimal(coverage))
    gamma = float(confidence)
    if not (0.0 < gamma < 1.0):
        raise ToleranceIntervalError("confidence must satisfy 0 < confidence < 1")

    if side == "lower":
        def score(rank: int) -> float:
            return one_sided_lower_rank_confidence(n, rank, p)

        # Larger r gives a larger lower bound and a narrower [X_(r), infinity).
        widest_rank = 1
        widest_score = score(widest_rank)
        if widest_score < gamma:
            return widest_rank, None, {
                "achieved_confidence": widest_score,
                "feasible": False,
                "side": side,
            }
        low, high = 1, n
        while low < high:
            mid = (low + high + 1) // 2
            if score(mid) >= gamma:
                low = mid
            else:
                high = mid - 1
        return low, None, {
            "achieved_confidence": score(low),
            "feasible": True,
            "side": side,
        }

    if side != "two-sided":
        raise ToleranceIntervalError("side must be 'two-sided' or 'lower'")

    def score(lower_rank: int) -> float:
        return two_sided_rank_confidence(n, lower_rank, p)

    widest_rank = 1
    widest_score = score(widest_rank)
    if widest_score < gamma:
        return widest_rank, n, {
            "achieved_confidence": widest_score,
            "feasible": False,
            "side": side,
        }

    # r=n//2 is the narrowest ordered symmetric pair for positive coverage.
    low, high = 1, n // 2
    while low < high:
        mid = (low + high + 1) // 2
        if score(mid) >= gamma:
            low = mid
        else:
            high = mid - 1

    lower_rank = low
    upper_rank = n - lower_rank + 1
    return lower_rank, upper_rank, {
        "achieved_confidence": score(lower_rank),
        "feasible": True,
        "side": side,
    }


def _is_nan(value: Any) -> bool:
    if isinstance(value, float):
        return math_isnan(value)
    if isinstance(value, Decimal):
        return value.is_nan()
    return False


def math_isnan(value: float) -> bool:
    import math

    return math.isnan(value)


class ToleranceAccumulator:
    """Incremental frequency state for one tolerance interval.

    The retained mapping has one key per distinct accepted value.  Counts are
    exact Python integers.  Merging accumulators adds their multiplicities, so
    shard order and shard boundaries cannot change the final order statistics.
    """

    def __init__(
        self,
        coverage: float | int | str | Decimal = 0.95,
        *,
        confidence: float | None = None,
        rank_rule: str = "symmetric_offsets",
        side: str = "two-sided",
        on_invalid: str = "error",
    ) -> None:
        self.coverage = coverage
        self.confidence = confidence
        self.rank_rule = rank_rule
        self.side = side
        self.on_invalid = on_invalid
        if side not in ("two-sided", "lower"):
            raise ToleranceIntervalError("side must be 'two-sided' or 'lower'")
        if side == "lower" and confidence is None:
            raise ToleranceIntervalError(
                "a one-sided lower tolerance bound requires confidence"
            )
        self._counts: dict[Any, int] = {}
        self.total = 0
        self.invalid_count = 0

    @property
    def frequencies(self) -> Mapping[Any, int]:
        return self._counts

    @property
    def distinct_count(self) -> int:
        return len(self._counts)

    def add(self, value: Any) -> None:
        if _is_nan(value) or value is None:
            self._reject_invalid(value)
            return
        self._counts[value] = self._counts.get(value, 0) + 1
        self.total += 1

    def add_many(self, values: Iterable[Any]) -> int:
        """Add an iterable in one hot loop and return the accepted count."""
        counts = self._counts
        accepted = 0
        invalid = 0
        for value in values:
            if value is None or _is_nan(value):
                invalid += 1
                continue
            counts[value] = counts.get(value, 0) + 1
            accepted += 1
        self.total += accepted
        self.invalid_count += invalid
        if invalid and self.on_invalid == "error":
            raise ToleranceIntervalError(
                f"{invalid} invalid or missing sample(s) were supplied"
            )
        return accepted

    def _reject_invalid(self, value: Any) -> None:
        self.invalid_count += 1
        if self.on_invalid == "error":
            raise ToleranceIntervalError(
                f"cannot order non-finite/non-numeric sample {value!r}"
            )

    def merge(self, other: "ToleranceAccumulator") -> "ToleranceAccumulator":
        if not isinstance(other, ToleranceAccumulator):
            raise TypeError("can only merge ToleranceAccumulator instances")
        for value, count in other._counts.items():
            self._counts[value] = self._counts.get(value, 0) + count
        self.total += other.total
        self.invalid_count += other.invalid_count
        return self

    def __iadd__(self, other: "ToleranceAccumulator") -> "ToleranceAccumulator":
        return self.merge(other)

    def _lower_boundary(
        self, values: list[Any], rank: int
    ) -> tuple[RankBoundary, int]:
        before_count = 0
        for index, value in enumerate(values):
            tie_count = self._counts[value]
            end_rank = before_count + tie_count
            if rank <= end_rank:
                boundary = RankBoundary(
                    value=value,
                    target_rank=rank,
                    distinct_index=index,
                    group_start_rank=before_count + 1,
                    group_end_rank=end_rank,
                    tie_count=tie_count,
                )
                return boundary, before_count
            before_count = end_rank
        raise ToleranceIntervalError(
            f"rank {rank} is outside sample n={self.total}"
        )

    def _upper_boundary(
        self, values: list[Any], rank: int
    ) -> tuple[RankBoundary, int]:
        after_count = 0
        for index in range(len(values) - 1, -1, -1):
            value = values[index]
            tie_count = self._counts[value]
            end_rank = self.total - after_count
            start_rank = end_rank - tie_count + 1
            if rank >= start_rank:
                boundary = RankBoundary(
                    value=value,
                    target_rank=rank,
                    distinct_index=index,
                    group_start_rank=start_rank,
                    group_end_rank=end_rank,
                    tie_count=tie_count,
                )
                return boundary, after_count
            after_count += tie_count
        raise ToleranceIntervalError(
            f"rank {rank} is outside sample n={self.total}"
        )

    def result(self) -> ToleranceResult:
        n = self.total
        if n == 0:
            return ToleranceResult(
                status="empty",
                n=0,
                distinct_count=0,
                coverage_target=float(coverage_decimal(self.coverage)),
                rank_rule=self.rank_rule,
                invalid_count=self.invalid_count,
                confidence_target=self.confidence,
                warnings=("no valid samples; no tolerance bounds can be selected",),
            )

        values = sorted(self._counts)

        achieved_confidence: float | None = None
        feasible = True
        warnings_list: list[str] = []
        rank_details: dict[str, Any] = {}

        if self.confidence is not None:
            lower_rank, upper_rank, rank_details = exact_confidence_ranks(
                n,
                self.coverage,
                self.confidence,
                side=self.side,
            )
            achieved_confidence = rank_details["achieved_confidence"]
            feasible = rank_details["feasible"]
            if not feasible:
                warnings_list.append(
                    "requested confidence is not attainable with this sample size; "
                    "the widest order-statistic interval is returned"
                )
            if self.side == "lower":
                upper_rank = None
        else:
            lower_rank, upper_rank, rank_details = fixed_coverage_ranks(
                n, self.coverage, self.rank_rule
            )

        lower_boundary, strict_below = self._lower_boundary(values, lower_rank)
        upper_boundary = (
            self._upper_boundary(values, upper_rank)
            if upper_rank is not None
            else None
        )
        strict_above = upper_boundary[1] if upper_boundary is not None else 0
        upper_boundary = upper_boundary[0] if upper_boundary is not None else None

        if upper_boundary is None:
            lower_value = lower_boundary.value
            upper_value = None
            nominal_coverage = None
        else:
            lower_value = lower_boundary.value
            upper_value = upper_boundary.value
            nominal_coverage = (upper_rank - lower_rank + 1) / n

        included_count = n - strict_below - strict_above

        return ToleranceResult(
            status="ok",
            n=n,
            distinct_count=len(values),
            coverage_target=float(coverage_decimal(self.coverage)),
            rank_rule=(
                "exact_confidence" if self.confidence is not None else self.rank_rule
            ),
            lower=lower_value,
            upper=upper_value,
            lower_boundary=lower_boundary,
            upper_boundary=upper_boundary,
            lower_rank=lower_rank,
            upper_rank=upper_rank,
            included_count=included_count,
            strict_below_count=strict_below,
            strict_above_count=strict_above,
            inclusive_coverage=included_count / n,
            nominal_rank_coverage=nominal_coverage,
            invalid_count=self.invalid_count,
            confidence_target=self.confidence,
            achieved_confidence=achieved_confidence,
            feasible=feasible,
            warnings=tuple(warnings_list),
        )


def tolerance_interval(
    values: Iterable[Any],
    coverage: float | int | str | Decimal = 0.95,
    *,
    confidence: float | None = None,
    rank_rule: str = "symmetric_offsets",
    side: str = "two-sided",
    on_invalid: str = "error",
) -> ToleranceResult:
    """Compute a tolerance interval from any iterable of orderable values.

    With ``confidence=None`` (the task's fixed-coverage mode), ranks are chosen
    directly from ``coverage`` by the deterministic ``rank_rule``.  Pass a
    confidence in ``(0, 1)`` to use the exact distribution-free
    ``(coverage, confidence)`` order-statistic rank rule.
    """
    accumulator = ToleranceAccumulator(
        coverage,
        confidence=confidence,
        rank_rule=rank_rule,
        side=side,
        on_invalid=on_invalid,
    )
    accumulator.add_many(values)
    return accumulator.result()
