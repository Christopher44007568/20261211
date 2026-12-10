"""Cross-worker sharded spectral normalization.

Public API:
    ShardSpec              - topology / sharding metadata for one 2-D matrix
    ShardedSpectralNorm    - nn.Module-style training layer (parametrization)
    sharded_spectral_norm  - functional one-shot forward (power iter + norm)
    power_iterate          - distributed power iteration only
    reference              - single-process high-precision reference helpers
"""
from .sharding import ShardSpec, shard_tensor, gather_shards
from .backend import CollectiveBackend, DistBackend, SimulatedBackend, SimWorld
from . import reference
from .power_iteration import (
    NUMERICAL_ZERO_EPS,
    init_singular_vectors,
    normalize_vector,
    power_iterate,
)
from .autograd import sharded_spectral_linear
from .spectral_norm import ShardedSpectralNorm, sharded_spectral_norm
from .checkpoint import StateMismatchError

__all__ = [
    "ShardSpec",
    "shard_tensor",
    "gather_shards",
    "CollectiveBackend",
    "DistBackend",
    "SimulatedBackend",
    "SimWorld",
    "NUMERICAL_ZERO_EPS",
    "init_singular_vectors",
    "power_iterate",
    "normalize_vector",
    "reference",
    "sharded_spectral_linear",
    "ShardedSpectralNorm",
    "sharded_spectral_norm",
    "StateMismatchError",
]
