"""Typed errors for configuration and evidence failures."""


class BayesDecisionError(ValueError):
    """Base class for invalid configuration, evidence, or shard input."""


class InvalidCostError(BayesDecisionError):
    """A cost matrix, action label, or tie order violates the contract."""


class InvalidEvidenceError(BayesDecisionError):
    """An evidence record cannot be interpreted safely."""


class DuplicateShardError(BayesDecisionError):
    """A shard identity was supplied more than once in strict mode."""
