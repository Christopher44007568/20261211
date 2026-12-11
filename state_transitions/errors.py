"""Explicit error types for multi-state transition statistics."""

from __future__ import annotations


class TransitionStatsError(Exception):
    """Base class for all transition-statistics errors."""


class MissingStateError(TransitionStatsError):
    """Raised when a missing state is not accepted by the chosen policy."""


class InvalidStateError(TransitionStatsError):
    """Raised when a state label cannot be used as a dictionary key."""


class InvalidCountError(TransitionStatsError):
    """Raised when an edge count is not a positive integer."""


class MappingConflictError(TransitionStatsError):
    """Raised when a label rename would merge distinct states unexpectedly."""


class CheckpointError(TransitionStatsError):
    """Raised when a checkpoint cannot be read or restored."""


class DuplicateShardError(TransitionStatsError):
    """Raised when the same shard identifier is processed twice."""
