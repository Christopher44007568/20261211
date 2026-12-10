"""Stateful aggregator for unordered candidate shards."""

from __future__ import annotations

from typing import Any, Iterable

from .core import (
    CandidateEntry,
    RankingConfig,
    RankingReport,
    add_candidate_entry,
    build_report_from_groups,
    normalize_candidate,
    normalize_record,
)


class RankingAggregator:
    """Accumulate candidate identities by active user.

    The aggregator intentionally waits until :meth:`finalize`. It keeps the
    complete deduplicated candidate set for every active user, so a relevant
    candidate in a late shard or at the tail of a user list can still affect
    the exact full-list metric.
    """

    def __init__(self, config: RankingConfig | None = None) -> None:
        self.config = config or RankingConfig()
        self._users: dict[Any, dict[Any, CandidateEntry]] = {}

    @property
    def user_count(self) -> int:
        return len(self._users)

    @property
    def unique_candidate_count(self) -> int:
        return sum(len(candidates) for candidates in self._users.values())

    @property
    def total_observations(self) -> int:
        return sum(
            entry.occurrences
            for candidates in self._users.values()
            for entry in candidates.values()
        )

    def declare_user(self, user_id: Any) -> "RankingAggregator":
        """Record an explicitly empty user in the aggregation state."""
        self._users.setdefault(user_id, {})
        return self

    def add_record(self, record: Any) -> "RankingAggregator":
        user_id, candidate_id, score, relevance = normalize_record(record)
        candidates = self._users.get(user_id)
        if candidates is None:
            candidates = {}
            self._users[user_id] = candidates
        add_candidate_entry(
            candidates,
            candidate_id,
            score,
            relevance,
            self.config,
        )
        return self

    def add_many(self, records: Iterable[Any]) -> "RankingAggregator":
        for record in records:
            self.add_record(record)
        return self

    # Shards are just iterables of the same flat record shape.
    add_shard = add_many

    def add_user_candidates(
        self,
        user_id: Any,
        candidates: Iterable[Any],
    ) -> "RankingAggregator":
        """Add candidates for a user from grouped input."""
        user_candidates = self._users.setdefault(user_id, {})
        for candidate in candidates:
            candidate_id, score, relevance = normalize_candidate(candidate)
            add_candidate_entry(
                user_candidates,
                candidate_id,
                score,
                relevance,
                self.config,
            )
        return self

    def merge(self, other: "RankingAggregator") -> "RankingAggregator":
        """Merge another aggregator's identity-keyed state.

        Merging is commutative for identical observations. Same
        ``(user_id, candidate_id)`` state is combined into one entry and its
        occurrence count is summed, so a repeated shard never creates a second
        metric gain.
        """
        if not isinstance(other, RankingAggregator):
            raise TypeError("other must be a RankingAggregator")

        for user_id, other_candidates in other._users.items():
            target = self._users.setdefault(user_id, {})
            for candidate_id, entry in other_candidates.items():
                add_candidate_entry(
                    target,
                    candidate_id,
                    entry.score,
                    entry.relevance,
                    self.config,
                    occurrences=entry.occurrences,
                )
        return self

    def finalize(self, include_ranking: bool = False) -> RankingReport:
        return build_report_from_groups(
            self._users,
            self.config,
            include_ranking=include_ranking,
        )

    def to_dict(self, include_ranking: bool = False) -> dict[str, Any]:
        return self.finalize().to_dict(include_ranking=include_ranking)

    def reset(self) -> "RankingAggregator":
        self._users.clear()
        return self

    def user_state(self, user_id: Any) -> dict[Any, CandidateEntry] | None:
        return self._users.get(user_id)
