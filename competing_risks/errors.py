"""Typed errors for competing-risk accumulation."""

from __future__ import annotations


class CompetingRiskError(ValueError):
    """Base class for invalid competing-risk inputs."""


class DataValidationError(CompetingRiskError):
    """Raised when a record or aggregated state violates the data contract."""


class EmptyEventTypeError(DataValidationError):
    """Raised when an empty event type is rejected by the selected policy."""
