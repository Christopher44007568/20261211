"""Checkpoint identity guards for sharded spectral normalization.

A checkpoint is only valid against an identical topology fingerprint. Reusing
an old estimator under a new matrix shape or a different partition would
silently change the power-iteration semantics, so that path raises
:class:`StateMismatchError` instead of reshaping buffers.
"""
from __future__ import annotations

from typing import Any


class StateMismatchError(RuntimeError):
    """Raised when a checkpoint's topology identity does not match runtime."""


def _check(name: str, stored: Any, current: Any) -> None:
    if stored != current:
        raise StateMismatchError(
            f"spectral-norm checkpoint mismatch for {name!r}: "
            f"stored={stored!r}, current={current!r}. Refusing to reuse an "
            "estimator whose shape/topology semantics changed.")


def check_snapshot(snap: dict | None, current_identity: dict,
                   n_power_iterations: int, eps: float) -> None:
    """Validate the embedded fingerprint before any buffer is overwritten."""
    if snap is None:
        raise StateMismatchError(
            "checkpoint lacks the spectral-norm identity snapshot")
    spec = snap.get("spec")
    if not isinstance(spec, dict):
        raise StateMismatchError("checkpoint snapshot has no spec entry")
    for key, current in current_identity.items():
        _check(key, spec.get(key), current)
    _check("n_power_iterations", snap.get("n_power_iterations"),
           n_power_iterations)
    _check("eps", snap.get("eps"), eps)
