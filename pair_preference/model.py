"""Data models and stable status codes for pairwise preference reports."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping


SCHEMA_VERSION = "1.0"


class RecordIssue:
    """Stable issue codes for records that cannot enter pair counts."""

    MISSING_ONE_SIDE = "missing_one_side"
    MISSING_BOTH_SIDES = "missing_both_sides"
    SAME_MODEL = "same_model"
    MISSING_OUTCOME = "missing_outcome"
    INVALID_OUTCOME = "invalid_outcome"
    UNPARSEABLE = "unparseable_record"


class ReportStatus:
    """Finite top-level states.

    The primary status describes the whole batch. Additional ``flags`` preserve
    simultaneous conditions such as ties and duplicate votes.
    """

    EMPTY = "empty"
    OK = "ok"
    ALL_TIES = "all_ties"
    ALL_MISSING_ONE_SIDE = "all_missing_one_side"
    ALL_MISSING_BOTH_SIDES = "all_missing_both_sides"
    ALL_INVALID = "all_invalid"


class PairStatus:
    DECISIVE = "decisive"
    TIE_ONLY = "tie_only"
    MIXED = "mixed_tie_and_decisive"


class Outcome:
    LEFT = "left"
    RIGHT = "right"
    TIE = "tie"

    CANONICAL_LOW = "canonical_low_wins"
    CANONICAL_HIGH = "canonical_high_wins"


@dataclass(frozen=True, slots=True)
class EvaluatorConfig:
    """Configuration for deterministic pairwise evaluation.

    ``confidence`` selects a Wilson interval. The implementation supports the
    common 0.90, 0.95 and 0.99 levels with high-precision normal quantiles.
    """

    confidence: float = 0.95
    deduplicate_votes: bool = True
    duplicate_policy: str = "vote_id"
    ranking_basis: str = "tie_adjusted"

    def __post_init__(self) -> None:
        if self.confidence not in (0.90, 0.95, 0.99):
            raise ValueError("confidence must be one of 0.90, 0.95, or 0.99")
        if self.duplicate_policy not in ("vote_id", "content", "none"):
            raise ValueError("duplicate_policy must be 'vote_id', 'content', or 'none'")
        if self.ranking_basis not in ("tie_adjusted", "strict_win", "decisive_win", "position_balanced"):
            raise ValueError("Unsupported ranking_basis")

    def to_dict(self) -> dict[str, Any]:
        return {
            "confidence": self.confidence,
            "deduplicate_votes": self.deduplicate_votes,
            "duplicate_policy": self.duplicate_policy,
            "ranking_basis": self.ranking_basis,
            "interval_method": "wilson",
            "reference_precision": 60,
        }


@dataclass(frozen=True, slots=True)
class Ballot:
    """One normalized, deduplicated comparison ballot."""

    vote_key: str | None
    pair_key: tuple[str, str]
    low_id: str
    high_id: str
    canonical_outcome: str
    low_is_presented_left: bool

    def signature(self) -> str:
        return "|".join(
            (
                self.low_id,
                self.high_id,
                self.canonical_outcome,
                "1" if self.low_is_presented_left else "0",
            )
        )


@dataclass(slots=True)
class ParsedRecord:
    ballot: Ballot | None = None
    issue: str | None = None
    vote_key: str | None = None


@dataclass(slots=True)
class IssueCounts:
    records_seen: int = 0
    valid_ballots: int = 0
    tie_ballots: int = 0
    decisive_ballots: int = 0
    duplicate_votes: int = 0
    missing_one_side: int = 0
    missing_both_sides: int = 0
    same_model: int = 0
    missing_outcome: int = 0
    invalid_outcome: int = 0
    unparseable: int = 0
    shard_count: int = 0

    def add_issue(self, code: str) -> None:
        if code == RecordIssue.MISSING_ONE_SIDE:
            self.missing_one_side += 1
        elif code == RecordIssue.MISSING_BOTH_SIDES:
            self.missing_both_sides += 1
        elif code == RecordIssue.SAME_MODEL:
            self.same_model += 1
        elif code == RecordIssue.MISSING_OUTCOME:
            self.missing_outcome += 1
        elif code == RecordIssue.INVALID_OUTCOME:
            self.invalid_outcome += 1
        elif code == RecordIssue.UNPARSEABLE:
            self.unparseable += 1
        else:
            raise ValueError(f"Unknown issue code: {code}")

    def merge(self, other: "IssueCounts") -> None:
        self.records_seen += other.records_seen
        self.valid_ballots += other.valid_ballots
        self.tie_ballots += other.tie_ballots
        self.decisive_ballots += other.decisive_ballots
        self.duplicate_votes += other.duplicate_votes
        self.missing_one_side += other.missing_one_side
        self.missing_both_sides += other.missing_both_sides
        self.same_model += other.same_model
        self.missing_outcome += other.missing_outcome
        self.invalid_outcome += other.invalid_outcome
        self.unparseable += other.unparseable
        self.shard_count += other.shard_count

    def invalid_record_count(self) -> int:
        return (
            self.missing_one_side
            + self.missing_both_sides
            + self.same_model
            + self.missing_outcome
            + self.invalid_outcome
            + self.unparseable
        )

    def to_dict(self) -> dict[str, int]:
        return {
            "records_seen": self.records_seen,
            "valid_ballots": self.valid_ballots,
            "tie_ballots": self.tie_ballots,
            "decisive_ballots": self.decisive_ballots,
            "duplicate_votes": self.duplicate_votes,
            "missing_one_side": self.missing_one_side,
            "missing_both_sides": self.missing_both_sides,
            "same_model": self.same_model,
            "missing_outcome": self.missing_outcome,
            "invalid_outcome": self.invalid_outcome,
            "unparseable": self.unparseable,
            "invalid_records": self.invalid_record_count(),
            "shard_count": self.shard_count,
        }


@dataclass(slots=True)
class PairState:
    """Fixed-size counter block for one canonical unordered model pair."""

    low_id: str
    high_id: str
    # Canonical low is presented on the left.
    low_left_low_wins: int = 0
    low_left_high_wins: int = 0
    low_left_ties: int = 0
    # Canonical high is presented on the left, so canonical low is on the right.
    high_left_low_wins: int = 0
    high_left_high_wins: int = 0
    high_left_ties: int = 0

    @property
    def low_wins(self) -> int:
        return self.low_left_low_wins + self.high_left_low_wins

    @property
    def high_wins(self) -> int:
        return self.low_left_high_wins + self.high_left_high_wins

    @property
    def ties(self) -> int:
        return self.low_left_ties + self.high_left_ties

    @property
    def total(self) -> int:
        return self.low_wins + self.high_wins + self.ties

    @property
    def decisive_total(self) -> int:
        return self.low_wins + self.high_wins

    def add_ballot(self, ballot: Ballot) -> None:
        if ballot.canonical_outcome == Outcome.TIE:
            if ballot.low_is_presented_left:
                self.low_left_ties += 1
            else:
                self.high_left_ties += 1
            return

        low_wins = ballot.canonical_outcome == Outcome.CANONICAL_LOW
        if ballot.low_is_presented_left:
            if low_wins:
                self.low_left_low_wins += 1
            else:
                self.low_left_high_wins += 1
        elif low_wins:
            self.high_left_low_wins += 1
        else:
            self.high_left_high_wins += 1

    def merge(self, other: "PairState") -> None:
        self.low_left_low_wins += other.low_left_low_wins
        self.low_left_high_wins += other.low_left_high_wins
        self.low_left_ties += other.low_left_ties
        self.high_left_low_wins += other.high_left_low_wins
        self.high_left_high_wins += other.high_left_high_wins
        self.high_left_ties += other.high_left_ties


@dataclass(slots=True)
class EvaluationReport:
    status: str
    flags: list[str]
    config: dict[str, Any]
    diagnostics: dict[str, int]
    pairs: list[dict[str, Any]]
    ranking: list[dict[str, Any]]
    position_bias: dict[str, Any]
    shard_reports: list[dict[str, Any]] = field(default_factory=list)
    schema_version: str = SCHEMA_VERSION

    @property
    def pair_map(self) -> dict[tuple[str, str], dict[str, Any]]:
        return {(item["model_low"], item["model_high"]): item for item in self.pairs}

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "status": self.status,
            "flags": list(self.flags),
            "config": dict(self.config),
            "diagnostics": dict(self.diagnostics),
            "pairs": [dict(item) for item in self.pairs],
            "ranking": [dict(item) for item in self.ranking],
            "position_bias": dict(self.position_bias),
            "shards": [dict(item) for item in self.shard_reports],
        }

    def to_json(self, *, indent: int = 2, sort_keys: bool = True) -> str:
        import json

        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent, sort_keys=sort_keys)


def as_mapping(value: Any) -> Mapping[str, Any] | None:
    if isinstance(value, Mapping):
        return value
    return None
