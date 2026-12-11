"""Fixed-size integer count state and shard summaries."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Iterable, Sequence

from .errors import InvalidCountError
from .prior import PriorSpec


GROUP_A = 0
GROUP_B = 1


def validate_count(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise InvalidCountError(f"{name} must be an integer count, not bool")
    if not isinstance(value, int):
        if isinstance(value, float) and value.is_integer():
            value = int(value)
        else:
            raise InvalidCountError(f"{name} must be a nonnegative integer")
    if value < 0:
        raise InvalidCountError(f"{name} must be nonnegative")
    return value


@dataclass
class CountState:
    """Four unbounded integer counters for two binary groups.

    The object has constant attribute count.  It does not store records, IDs,
    timestamps, or shard history.
    """

    a_success: int = 0
    a_failure: int = 0
    b_success: int = 0
    b_failure: int = 0
    updates: int = 0
    missing: int = 0

    def __post_init__(self) -> None:
        self.a_success = validate_count(self.a_success, "a_success")
        self.a_failure = validate_count(self.a_failure, "a_failure")
        self.b_success = validate_count(self.b_success, "b_success")
        self.b_failure = validate_count(self.b_failure, "b_failure")
        self.updates = validate_count(self.updates, "updates")
        self.missing = validate_count(self.missing, "missing")

    @property
    def a_trials(self) -> int:
        return self.a_success + self.a_failure

    @property
    def b_trials(self) -> int:
        return self.b_success + self.b_failure

    @property
    def total_success(self) -> int:
        return self.a_success + self.b_success

    @property
    def total_failure(self) -> int:
        return self.a_failure + self.b_failure

    @property
    def total_trials(self) -> int:
        return self.a_trials + self.b_trials

    def add_binary(self, group: int, success: bool | int) -> None:
        """Add one binary observation through the fastest internal path."""

        if group == GROUP_A:
            if success:
                self.a_success += 1
            else:
                self.a_failure += 1
        elif group == GROUP_B:
            if success:
                self.b_success += 1
            else:
                self.b_failure += 1
        else:
            raise InvalidCountError(f"group must be 0/A or 1/B, got {group!r}")
        self.updates += 1

    def add_counts(
        self,
        group: int,
        successes: int = 0,
        failures: int = 0,
    ) -> int:
        """Add an aggregate count block and return the number of observations."""

        successes = validate_count(successes, "successes")
        failures = validate_count(failures, "failures")
        if group == GROUP_A:
            self.a_success += successes
            self.a_failure += failures
        elif group == GROUP_B:
            self.b_success += successes
            self.b_failure += failures
        else:
            raise InvalidCountError(f"group must be 0/A or 1/B, got {group!r}")
        observed = successes + failures
        self.updates += observed
        return observed

    def add_missing(self, count: int = 1) -> None:
        self.missing += validate_count(count, "missing")

    def add_state(self, other: "CountState") -> None:
        self.a_success += other.a_success
        self.a_failure += other.a_failure
        self.b_success += other.b_success
        self.b_failure += other.b_failure
        self.updates += other.updates
        self.missing += other.missing

    def snapshot(self) -> "CountState":
        return replace(self)

    def summary(self, shard_id: str | None = None) -> "ShardSummary":
        return ShardSummary.from_state(self, shard_id=shard_id)

    def to_dict(self) -> dict[str, int]:
        return {
            "group_a_success": self.a_success,
            "group_a_failure": self.a_failure,
            "group_b_success": self.b_success,
            "group_b_failure": self.b_failure,
            "evidence_updates": self.updates,
            "missing_updates": self.missing,
        }


@dataclass(frozen=True)
class ShardSummary:
    """Immutable mergeable fragment containing only integer sufficient counts."""

    a_success: int
    a_failure: int
    b_success: int
    b_failure: int
    evidence_updates: int = 0
    missing_updates: int = 0
    shard_id: str | None = None

    def __post_init__(self) -> None:
        for name in (
            "a_success",
            "a_failure",
            "b_success",
            "b_failure",
            "evidence_updates",
            "missing_updates",
        ):
            object.__setattr__(self, name, validate_count(getattr(self, name), name))

    @classmethod
    def from_state(cls, state: CountState, shard_id: str | None = None) -> "ShardSummary":
        return cls(
            a_success=state.a_success,
            a_failure=state.a_failure,
            b_success=state.b_success,
            b_failure=state.b_failure,
            evidence_updates=state.updates,
            missing_updates=state.missing,
            shard_id=shard_id,
        )

    def to_state(self) -> CountState:
        return CountState(
            a_success=self.a_success,
            a_failure=self.a_failure,
            b_success=self.b_success,
            b_failure=self.b_failure,
            updates=self.evidence_updates,
            missing=self.missing_updates,
        )

    def to_dict(self) -> dict[str, Any]:
        result = self.to_state().to_dict()
        result["shard_id"] = self.shard_id
        return result


def merge_states(summaries: Iterable[CountState | ShardSummary]) -> CountState:
    """Add count fragments in any order.

    Merge is integer addition only.  It never subtracts two logarithms or
    log-evidence values, so it cannot produce ``inf - inf``.
    """

    merged = CountState()
    for fragment in summaries:
        if isinstance(fragment, ShardSummary):
            merged.add_state(fragment.to_state())
        elif isinstance(fragment, CountState):
            merged.add_state(fragment)
        else:
            raise TypeError("summaries must be CountState or ShardSummary instances")
    return merged


def merge_shards(
    summaries: Sequence[ShardSummary | CountState],
    prior_scale: Any = None,
    *,
    prior_alpha: Any = None,
    prior_beta: Any = None,
    prior_mean: Any = 0.5,
    credible_level: float = 0.95,
) -> "BayesFactorTracker":
    """Merge shard counts and return a tracker configured with the same prior."""

    # Import locally to avoid a circular import between state and tracker.
    from .tracker import BayesFactorTracker

    prior = PriorSpec.create(
        prior_scale,
        prior_alpha=prior_alpha,
        prior_beta=prior_beta,
        prior_mean=prior_mean,
    )
    merged = merge_states(summaries)
    return BayesFactorTracker(
        prior=prior,
        credible_level=credible_level,
        state=merged,
    )
