from __future__ import annotations

import hashlib
from array import array
from collections.abc import Iterable

from .hashing import double_state_hash, int8_state_hash, update_hash
from .ledger import VersionLedger
from .model import (
    CommitResult,
    LedgerEntry,
    Proposal,
    RejectReason,
    Update,
    validate_dimensions,
    validate_scale,
    validate_worker_ids,
)
from .replicas import LowPrecisionWorker, apply_low_precision_update


class MixedPrecisionCoordinator:
    """Owns the authoritative high-precision replica and the shared ledger."""

    FULL_PRECISION_ELEMENT_COST = 1.0
    LOW_PRECISION_ELEMENT_COST = 0.5

    def __init__(self, dimensions: int, worker_ids: Iterable[str], scale: float) -> None:
        validate_dimensions(dimensions)
        self._dimensions = dimensions
        self._worker_ids = validate_worker_ids(tuple(worker_ids))
        validate_scale(scale)
        self.scale = float(scale)
        self._master = array("d", [0.0]) * dimensions
        self._low_precision = array("b", [0]) * dimensions
        self._ledger = VersionLedger()
        self._connected_workers: dict[str, LowPrecisionWorker] = {}
        self._seen_commit_ids = bytearray()
        self._seen_operation_ids = bytearray()
        self._applied_delta_count = 0

    @property
    def dimensions(self) -> int:
        return self._dimensions

    @property
    def ledger(self) -> VersionLedger:
        return self._ledger

    @property
    def master_values(self) -> array:
        return self._master

    @property
    def low_precision_values(self) -> array:
        return self._low_precision

    @property
    def master_state_hash(self) -> str:
        return double_state_hash(self._master)

    @property
    def low_precision_state_hash(self) -> str:
        return int8_state_hash(self._low_precision)

    @property
    def applied_delta_count(self) -> int:
        return self._applied_delta_count

    def make_worker(self, worker_id: str) -> LowPrecisionWorker:
        if worker_id not in self._worker_ids:
            raise ValueError(f"unknown worker {worker_id}")
        worker = LowPrecisionWorker(worker_id, self._dimensions, self.scale)
        worker.attach_state(self._low_precision)
        self.sync_worker(worker)
        self._connected_workers[worker_id] = worker
        return worker

    def sync_worker(self, worker: LowPrecisionWorker) -> None:
        if worker.worker_id not in self._worker_ids:
            raise ValueError(f"unknown worker {worker.worker_id}")
        if worker.dimensions != self._dimensions or worker.scale != self.scale:
            raise ValueError("worker configuration does not match coordinator")
        worker.sync_from(
            version=self._ledger.version,
            epoch=self._ledger.epoch,
            head_hash=self._ledger.head_hash,
            master_values=self._master,
        )

    def commit(self, proposal: Proposal) -> CommitResult:
        reason = self._rejection_reason(proposal)
        master_hash_before = self.master_state_hash
        low_hash_before = self.low_precision_state_hash
        operation_hash = update_hash(proposal.update)

        if reason is not None:
            entry = self._ledger.append_rejected(
                worker_id=proposal.worker_id,
                operation_id=proposal.update.operation_id,
                commit_id=proposal.commit_id,
                update_hash_value=operation_hash,
                master_state_hash=master_hash_before,
                low_precision_state_hash=low_hash_before,
                reason=reason,
            )
            return CommitResult(
                accepted=False,
                version=self._ledger.version,
                epoch=self._ledger.epoch,
                head_hash=self._ledger.head_hash,
                entry=entry,
                reason=reason,
            )

        expected_low_precision = array("b", self._low_precision)
        apply_low_precision_update(expected_low_precision, proposal.update.deltas, self.scale)
        if proposal.low_precision_after != bytes(expected_low_precision):
            reason = RejectReason.STALE_BASE
            entry = self._ledger.append_rejected(
                worker_id=proposal.worker_id,
                operation_id=proposal.update.operation_id,
                commit_id=proposal.commit_id,
                update_hash_value=operation_hash,
                master_state_hash=master_hash_before,
                low_precision_state_hash=low_hash_before,
                reason=reason,
            )
            return CommitResult(
                accepted=False,
                version=self._ledger.version,
                epoch=self._ledger.epoch,
                head_hash=self._ledger.head_hash,
                entry=entry,
                reason=reason,
            )

        for index, delta in proposal.update.deltas.items():
            if index >= self._dimensions:
                raise IndexError(f"delta index {index} is outside {self._dimensions} dimensions")
            self._master[index] += float(delta)
        self._low_precision[:] = expected_low_precision
        self._seen_commit_ids.extend(self._commit_key(proposal.commit_id))
        self._seen_operation_ids.extend(self._operation_key(proposal.update.operation_id))
        self._applied_delta_count += len(proposal.update.deltas)

        entry = self._ledger.append_accepted(
            worker_id=proposal.worker_id,
            operation_id=proposal.update.operation_id,
            commit_id=proposal.commit_id,
            update_hash_value=operation_hash,
            master_state_hash=self.master_state_hash,
            low_precision_state_hash=self.low_precision_state_hash,
        )
        connected_worker = self._connected_workers.get(proposal.worker_id)
        if connected_worker is not None:
            connected_worker.accept_proposal(
                proposal,
                version=self._ledger.version,
                epoch=self._ledger.epoch,
                head_hash=self._ledger.head_hash,
            )
        return CommitResult(
            accepted=True,
            version=self._ledger.version,
            epoch=self._ledger.epoch,
            head_hash=self._ledger.head_hash,
            entry=entry,
            reason=None,
        )

    def rollback(
        self,
        target_version: int,
        update_history: Iterable[Update],
    ) -> tuple[LedgerEntry, ...]:
        if target_version < 0 or target_version > self._ledger.version:
            raise IndexError("rollback target is outside the accepted chain")

        updates_by_hash = {update_hash(update): update for update in update_history}
        chain = self._ledger.accepted_chain()[:target_version]
        rebuilt_master = array("d", [0.0]) * self._dimensions
        applied_delta_count = 0
        for entry in chain:
            update = updates_by_hash.get(entry.update_hash)
            if update is None:
                raise KeyError(f"missing verified update for ledger version {entry.version}")
            for index, delta in update.deltas.items():
                if index >= self._dimensions:
                    raise IndexError(
                        f"delta index {index} is outside {self._dimensions} dimensions"
                    )
                rebuilt_master[index] += float(delta)
            applied_delta_count += len(update.deltas)

        removed = self._ledger.truncate_accepted(target_version)
        self._master = rebuilt_master
        self._low_precision[:] = array("b", [0]) * self._dimensions
        for index, master_value in enumerate(self._master):
            quantized = int(round(master_value / self.scale))
            self._low_precision[index] = max(-128, min(127, quantized))
        self._applied_delta_count = applied_delta_count
        self._seen_commit_ids = bytearray()
        self._seen_operation_ids = bytearray()
        for entry in self._ledger.accepted_chain():
            self._seen_commit_ids.extend(self._commit_key(entry.commit_id))
            self._seen_operation_ids.extend(self._operation_key(entry.operation_id))
        self._connected_workers.clear()
        return removed

    def total_state_bytes(self) -> int:
        seen_bytes = len(self._seen_commit_ids) + len(self._seen_operation_ids)
        connected_worker_bytes = sum(
            len(worker.values)
            for worker in self._connected_workers.values()
            if worker.values.buffer_info()[0] != self._low_precision.buffer_info()[0]
        )
        return (
            self.replica_state_bytes()
            + self._ledger.storage_bytes
            + seen_bytes
            + connected_worker_bytes
        )

    def replica_state_bytes(self) -> int:
        master_bytes = self._master.itemsize * len(self._master)
        low_precision_bytes = self._low_precision.itemsize * len(self._low_precision)
        return master_bytes + low_precision_bytes

    def full_precision_state_bytes(self) -> int:
        return array("d", [0.0]).itemsize * self._dimensions

    def state_resource_ratio(self) -> float:
        return self.total_state_bytes() / self.full_precision_state_bytes()

    def processing_work_units(self) -> float:
        return self._applied_delta_count * (
            self.FULL_PRECISION_ELEMENT_COST + self.LOW_PRECISION_ELEMENT_COST
        )

    def full_precision_work_units(self) -> float:
        return self._applied_delta_count * self.FULL_PRECISION_ELEMENT_COST

    def processing_ratio(self) -> float:
        if self._applied_delta_count == 0:
            return 1.0
        return self.processing_work_units() / self.full_precision_work_units()

    def _rejection_reason(self, proposal: Proposal) -> RejectReason | None:
        if proposal.worker_id not in self._worker_ids:
            return RejectReason.UNKNOWN_WORKER
        if self._commit_key(proposal.commit_id) in self._seen_commit_ids:
            return RejectReason.DUPLICATE_COMMIT
        if self._operation_key(proposal.update.operation_id) in self._seen_operation_ids:
            return RejectReason.REUSED_OPERATION
        if (
            proposal.base_version != self._ledger.version
            or proposal.base_epoch != self._ledger.epoch
            or proposal.base_head_hash != self._ledger.head_hash
        ):
            return RejectReason.STALE_BASE
        return None

    @staticmethod
    def _commit_key(commit_id: str) -> bytes:
        return hashlib.blake2b(commit_id.encode("utf-8"), digest_size=16).digest()

    @staticmethod
    def _operation_key(operation_id: str) -> bytes:
        return hashlib.blake2b(operation_id.encode("utf-8"), digest_size=16).digest()
