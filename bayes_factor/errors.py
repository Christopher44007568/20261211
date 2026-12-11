"""Exception types used by the Bayesian factor package."""

from __future__ import annotations


class BayesFactorError(ValueError):
    """Base class for all input and numerical contract errors."""


class InvalidPriorError(BayesFactorError):
    """Raised when a prior scale or Beta parameter is not valid."""


class InvalidCountError(BayesFactorError):
    """Raised when counts are negative or cannot be represented as integers."""


class InvalidRecordError(BayesFactorError):
    """Raised when an evidence record does not match a supported shape."""


class NumericalBoundaryError(BayesFactorError):
    """Raised when a requested numerical result is outside the supported domain."""
