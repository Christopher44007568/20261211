"""Exceptions for grouped equal-opportunity evaluation."""


class EqualOpportunityError(ValueError):
    """Base class for invalid equal-opportunity input."""


class MissingGroupError(EqualOpportunityError):
    """Raised when a group label is absent or empty."""


class InvalidLabelError(EqualOpportunityError):
    """Raised when a real label or prediction is not binary."""


class GroupTypeError(EqualOpportunityError):
    """Raised when group labels mix incompatible hashable types."""
