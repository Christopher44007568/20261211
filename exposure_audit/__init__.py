"""Deterministic exposure-bias audit statistics.

The package implements event-time sliding windows, exact idempotent event
handling, position exposure rates, inverse-propensity weights, and a high
precision batch reference.
"""

from .model import (
    AuditConfig,
    AuditEvent,
    PositionReport,
    WindowReport,
    Status,
    coerce_event,
)
from .reference import high_precision_windows, reference_window
from .stream import ExposureAuditor, audit_events, sliding_window_starts

__all__ = [
    "AuditConfig",
    "AuditEvent",
    "PositionReport",
    "WindowReport",
    "Status",
    "ExposureAuditor",
    "audit_events",
    "coerce_event",
    "high_precision_windows",
    "reference_window",
    "sliding_window_starts",
]

__version__ = "1.0.0"
