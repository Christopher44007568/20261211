"""Topology-independent sample identity and deterministic counter streams.

The perturbation sign used for zero-gradient elements is a pure function of
the master seed, training step, sample id and feature index.  It never reads
a worker-local RNG, so moving a sample to another execution unit cannot change
its perturbation stream.
"""

from __future__ import annotations

import hashlib
from typing import Iterable

import numpy as np

MASK64 = np.uint64(0xFFFFFFFFFFFFFFFF)


def splitmix64_array(values: np.ndarray) -> np.ndarray:
    """Vectorized SplitMix64 permutation with uint64 overflow semantics."""
    with np.errstate(over="ignore"):
        z = np.asarray(values, dtype=np.uint64).copy()
        z = z + np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))


def deterministic_signs(
    seed: int,
    generation_step: int,
    sample_ids: Iterable[int] | np.ndarray,
    dim: int,
    *,
    domain: int = 0,
) -> np.ndarray:
    """Return deterministic ``+1/-1`` signs with shape ``(len(sample_ids), dim)``."""
    ids = np.asarray(list(sample_ids), dtype=np.int64).reshape(-1).astype(np.uint64)
    if dim < 0:
        raise ValueError("dim must be non-negative")

    features = np.arange(dim, dtype=np.uint64)[None, :]
    with np.errstate(over="ignore"):
        z = np.full(
            (ids.shape[0], dim),
            np.uint64(int(seed) & 0xFFFFFFFFFFFFFFFF),
            dtype=np.uint64,
        )
        z ^= np.uint64(int(generation_step) & 0xFFFFFFFFFFFFFFFF) * np.uint64(
            0x9E3779B97F4A7C15
        )
        z ^= ids[:, None] * np.uint64(0xD1B54A32D192ED03)
        z ^= features * np.uint64(0xC2B2AE3D27D4EB4F)
        z ^= np.uint64(int(domain) & 0xFFFFFFFFFFFFFFFF) * np.uint64(
            0x165667B19E3779F9
        )
        digest_words = splitmix64_array(z)
    return np.where((digest_words & np.uint64(1)) == 0, 1.0, -1.0).astype(np.float64)


def tensor_digest(tensor) -> str:
    """SHA-256 digest of a CPU tensor's contiguous bytes."""
    array = tensor.detach().cpu().contiguous().numpy()
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def canonical_float_list(tensor) -> list[float]:
    return [float(value) for value in tensor.detach().cpu().reshape(-1).tolist()]
