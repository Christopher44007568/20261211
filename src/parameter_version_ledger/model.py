from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Mapping, Sequence


class RejectReason(str, Enum):
    """Causal reasons that can cause a low-precision proposal to be rejected."""

    DUPLICATE_COMMIT = "duplicate_commit"
    REUSED_OPERATION = "reused_operation"
    STALE_BASE = "stale_base"
    UNKNOWN_WORKER = "unknown_worker"


@dataclass(frozen=True, slots=True)
class Update:
    """A parameter update identified by its operation id and sparse indices."""

    operation_id: str
    deltas: Mapping[int, float]

    def __post_init__(self) -> None:
        if not self.operation_id:
            raise ValueError("operation_id must be non-empty")
        if not self.deltas:
            raise ValueError("deltas must be non-empty")
        for index, delta in self.deltas.items():
            if not isinstance(index, int) or index < 0:
                raise ValueError("delta indices must be non-negative integers")
            if not isinstance(delta, (int, float)) or not float(delta) == float(delta):
                raise ValueError("delta values must be finite numbers")


@dataclass(frozen=True, slots=True)
class Proposal:
    """A low-precision worker's proposal for one causal update."""

    worker_id: str
    commit_id: str
    update: Update
    base_version: int
    base_epoch: int
    base_head_hash: str
    low_precision_after: bytes

    def __post_init__(self) -> None:
        if not self.worker_id:
            raise ValueError("worker_id must be non-empty")
        if not self.commit_id:
            raise ValueError("commit_id must be non-empty")
        if self.base_version < 0 or self.base_epoch < 0:
            raise ValueError("base version and epoch must be non-negative")
        if not self.base_head_hash:
            raise ValueError("base_head_hash must be non-empty")
        if not self.low_precision_after:
            raise ValueError("low_precision_after must be non-empty")


@dataclass(frozen=True, slots=True)
class LedgerEntry:
    """One immutable ledger event.

    Accepted events extend the update chain through ``head_hash``. Rejected
    events remain auditable through ``audit_hash`` while leaving the head chain
    and the high-precision state unchanged.
    """

    sequence: int
    kind: str
    version: int
    epoch: int
    worker_id: str
    operation_id: str
    commit_id: str
    reason: str
    update_hash: str
    master_state_hash: str
    low_precision_state_hash: str
    previous_head_hash: str
    head_hash: str
    audit_hash: str


@dataclass(frozen=True, slots=True)
class CommitResult:
    accepted: bool
    version: int
    epoch: int
    head_hash: str
    entry: LedgerEntry
    reason: RejectReason | None


def validate_dimensions(dimensions: int) -> None:
    if not isinstance(dimensions, int) or dimensions <= 0:
        raise ValueError("dimensions must be a positive integer")


def validate_scale(scale: float) -> None:
    if not isinstance(scale, (int, float)) or not float(scale) == float(scale) or scale <= 0:
        raise ValueError("scale must be a positive finite number")


def validate_worker_ids(worker_ids: Sequence[str]) -> tuple[str, ...]:
    workers = tuple(worker_ids)
    if not workers:
        raise ValueError("at least one worker is required")
    if any(not worker_id for worker_id in workers):
        raise ValueError("worker ids must be non-empty")
    if len(set(workers)) != len(workers):
        raise ValueError("worker ids must be unique")
    return workers
