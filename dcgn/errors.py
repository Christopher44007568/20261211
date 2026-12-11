"""Typed errors for the distributed channel-group normalization component."""

from __future__ import annotations


class DCGNError(RuntimeError):
    """Base class for all deterministic DCGN failures."""


class PlanError(DCGNError, ValueError):
    """The channel-group plan is invalid or changes group identity."""


class TopologyError(DCGNError, ValueError):
    """Node shards do not form an exact, non-overlapping partition."""


class CheckpointError(DCGNError):
    """A checkpoint or journal contribution is missing, corrupt, or incompatible."""


class KernelError(DCGNError):
    """The native or pure-Python kernel failed."""


class NumericalGateError(DCGNError):
    """A numerical, identity, performance, or memory gate failed."""
