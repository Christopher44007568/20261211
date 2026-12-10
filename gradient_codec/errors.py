"""Exception types for the gradient codec chain."""

from __future__ import annotations


class GradientCodecError(Exception):
    """Base class for all codec and link failures."""


class FrameError(GradientCodecError):
    """A wire frame is truncated, corrupt, or has an unsupported format."""


class BlockCodecError(GradientCodecError):
    """A vector cannot be encoded or decoded with the block format."""


class NodeGuardError(GradientCodecError):
    """A worker gradient fails the node safety contract."""
