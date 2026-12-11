from __future__ import annotations

import struct
from collections.abc import Iterator

from .hashing import GENESIS_HASH, audit_hash, entry_hash
from .model import LedgerEntry, RejectReason

DIGEST_BYTES = 32
STORED_GENESIS = b"\x00" * DIGEST_BYTES
RECORD_FORMAT = (
    f">IIII{DIGEST_BYTES}s{DIGEST_BYTES}s{DIGEST_BYTES}s"
    f"{DIGEST_BYTES}s{DIGEST_BYTES}s{DIGEST_BYTES}sH"
)
RECORD_SIZE = struct.calcsize(RECORD_FORMAT)
KIND_TO_CODE = {"accepted": 1, "rejected": 2, "rollback": 3}
CODE_TO_KIND = {code: kind for kind, code in KIND_TO_CODE.items()}


def _head_hash_text(value: bytes) -> str:
    if value == STORED_GENESIS:
        return GENESIS_HASH
    return value.hex()


def _hash_or_genesis_text(value: bytes) -> str:
    if value == STORED_GENESIS:
        return GENESIS_HASH
    return value.hex()


def _optional_hash_text(value: bytes, kind: str) -> str:
    if kind == "rollback":
        return ""
    return _hash_or_genesis_text(value)


def _stored_text(value: str) -> bytes:
    if value == GENESIS_HASH:
        return STORED_GENESIS
    if not value:
        return b""
    return bytes.fromhex(value)


def _encode_text(value: str) -> bytes:
    encoded = value.encode("utf-8")
    return struct.pack(">H", len(encoded)) + encoded


def _decode_text(blob: bytes, offset: int) -> tuple[str, int]:
    length = struct.unpack_from(">H", blob, offset)[0]
    start = offset + 2
    return blob[start : start + length].decode("utf-8"), start + length


class VersionLedger:
    """Compact append-only causal ledger shared by both replicas."""

    def __init__(self) -> None:
        self._blob = bytearray()
        self._record_count = 0
        self._head_hash = GENESIS_HASH
        self._audit_hash = GENESIS_HASH
        self._version = 0
        self._epoch = 0

    @property
    def version(self) -> int:
        return self._version

    @property
    def epoch(self) -> int:
        return self._epoch

    @property
    def head_hash(self) -> str:
        return self._head_hash

    @property
    def storage_bytes(self) -> int:
        return len(self._blob)

    @property
    def record_count(self) -> int:
        return self._record_count

    @property
    def entries(self) -> tuple[LedgerEntry, ...]:
        return tuple(self._iter_entries())

    def accepted_chain(self) -> tuple[LedgerEntry, ...]:
        entries_by_head = {}
        for entry in self._iter_entries():
            if entry.kind == "accepted":
                entries_by_head[entry.head_hash] = entry
            elif entry.kind == "rollback":
                entries_by_head.pop(entry.previous_head_hash, None)

        chain = []
        cursor = self._head_hash
        while cursor != GENESIS_HASH:
            entry = entries_by_head[cursor]
            chain.append(entry)
            cursor = entry.previous_head_hash
        chain.reverse()
        return tuple(chain)

    def audit_chain_is_valid(self) -> bool:
        expected_audit_hash = GENESIS_HASH
        expected_head_hash = GENESIS_HASH

        for entry in self._iter_entries():
            if entry.kind == "accepted":
                expected_head_hash = self._validate_accepted_entry(entry, expected_head_hash)
                if expected_head_hash is None:
                    return False
            elif entry.kind == "rejected":
                if entry.previous_head_hash != expected_head_hash:
                    return False
                if entry.head_hash != expected_head_hash:
                    return False
            elif entry.kind == "rollback":
                if entry.previous_head_hash != expected_head_hash:
                    return False
                expected_head_hash = entry.head_hash
            else:
                return False

            if entry.audit_hash != self._audit_hash_for(entry, expected_audit_hash):
                return False
            expected_audit_hash = entry.audit_hash

        return expected_head_hash == self._head_hash

    def _validate_accepted_entry(self, entry: LedgerEntry, expected_head_hash: str) -> str | None:
        if entry.previous_head_hash == expected_head_hash:
            if entry.head_hash != self._head_hash_for(entry):
                return None
            return entry.head_hash

        rollback_entry = self._rollback_by_previous_head(entry.previous_head_hash)
        if rollback_entry is None or rollback_entry.sequence > entry.sequence:
            return None
        if entry.head_hash != self._head_hash_for(entry):
            return None
        return entry.head_hash

    def _rollback_by_previous_head(self, previous_head_hash: str) -> LedgerEntry | None:
        for entry in self._iter_entries():
            if entry.kind == "rollback" and entry.head_hash == previous_head_hash:
                return entry
        return None

    def append_accepted(
        self,
        *,
        worker_id: str,
        operation_id: str,
        commit_id: str,
        update_hash_value: str,
        master_state_hash: str,
        low_precision_state_hash: str,
    ) -> LedgerEntry:
        self._version += 1
        previous_head_hash = self._head_hash
        fields = {
            "kind": "accepted",
            "version": self._version,
            "epoch": self._epoch,
            "worker_id": worker_id,
            "operation_id": operation_id,
            "commit_id": commit_id,
            "update_hash": update_hash_value,
            "master_state_hash": master_state_hash,
            "low_precision_state_hash": low_precision_state_hash,
            "previous_head_hash": previous_head_hash,
        }
        new_head_hash = entry_hash(previous_head_hash, fields)
        audit_fields = {**fields, "head_hash": new_head_hash}
        new_audit_hash = audit_hash(self._audit_hash, audit_fields)
        entry = LedgerEntry(
            sequence=self._record_count,
            kind="accepted",
            version=self._version,
            epoch=self._epoch,
            worker_id=worker_id,
            operation_id=operation_id,
            commit_id=commit_id,
            reason="",
            update_hash=update_hash_value,
            master_state_hash=master_state_hash,
            low_precision_state_hash=low_precision_state_hash,
            previous_head_hash=previous_head_hash,
            head_hash=new_head_hash,
            audit_hash=new_audit_hash,
        )
        self._append(entry)
        self._record_count += 1
        self._head_hash = new_head_hash
        self._audit_hash = new_audit_hash
        return entry

    def append_rejected(
        self,
        *,
        worker_id: str,
        operation_id: str,
        commit_id: str,
        update_hash_value: str,
        master_state_hash: str,
        low_precision_state_hash: str,
        reason: RejectReason,
    ) -> LedgerEntry:
        previous_head_hash = self._head_hash
        fields = {
            "kind": "rejected",
            "version": self._version,
            "epoch": self._epoch,
            "worker_id": worker_id,
            "operation_id": operation_id,
            "commit_id": commit_id,
            "reason": reason.value,
            "update_hash": update_hash_value,
            "master_state_hash": master_state_hash,
            "low_precision_state_hash": low_precision_state_hash,
            "previous_head_hash": previous_head_hash,
            "head_hash": previous_head_hash,
        }
        new_audit_hash = audit_hash(self._audit_hash, fields)
        rollback_sequence = self._record_count
        entry = LedgerEntry(
            sequence=rollback_sequence,
            kind="rejected",
            version=self._version,
            epoch=self._epoch,
            worker_id=worker_id,
            operation_id=operation_id,
            commit_id=commit_id,
            reason=reason.value,
            update_hash=update_hash_value,
            master_state_hash=master_state_hash,
            low_precision_state_hash=low_precision_state_hash,
            previous_head_hash=previous_head_hash,
            head_hash=previous_head_hash,
            audit_hash=new_audit_hash,
        )
        self._append(entry)
        self._record_count += 1
        self._audit_hash = new_audit_hash
        return entry

    def truncate_accepted(self, target_version: int) -> tuple[LedgerEntry, ...]:
        if target_version < 0 or target_version > self._version:
            raise IndexError("rollback target is outside the accepted chain")

        current_chain = self.accepted_chain()
        removed = tuple(entry for entry in current_chain if entry.version > target_version)
        if target_version:
            target_head_hash = current_chain[target_version - 1].head_hash
        else:
            target_head_hash = GENESIS_HASH
        self._version = target_version
        self._epoch += 1
        rollback_sequence = self._record_count
        fields = {
            "kind": "rollback",
            "version": target_version,
            "epoch": self._epoch,
            "worker_id": "__coordinator__",
            "operation_id": f"__rollback__:{target_version}",
            "commit_id": f"rollback-{rollback_sequence}",
            "reason": "rollback",
            "update_hash": "",
            "master_state_hash": "",
            "low_precision_state_hash": "",
            "previous_head_hash": self._head_hash,
            "head_hash": target_head_hash,
        }
        new_audit_hash = audit_hash(self._audit_hash, fields)
        entry = LedgerEntry(
            sequence=rollback_sequence,
            kind="rollback",
            version=target_version,
            epoch=self._epoch,
            worker_id="__coordinator__",
            operation_id=f"__rollback__:{target_version}",
            commit_id=f"rollback-{rollback_sequence}",
            reason="rollback",
            update_hash="",
            master_state_hash="",
            low_precision_state_hash="",
            previous_head_hash=self._head_hash,
            head_hash=target_head_hash,
            audit_hash=new_audit_hash,
        )
        self._append(entry)
        self._record_count += 1
        self._head_hash = target_head_hash
        self._audit_hash = new_audit_hash
        return removed

    def _append(self, entry: LedgerEntry) -> None:
        reason_length = len(entry.reason.encode("utf-8"))
        self._blob.extend(
            struct.pack(
                RECORD_FORMAT,
                KIND_TO_CODE[entry.kind],
                entry.version,
                entry.epoch,
                entry.sequence,
                _stored_text(entry.update_hash),
                _stored_text(entry.master_state_hash),
                _stored_text(entry.low_precision_state_hash),
                _stored_text(entry.previous_head_hash),
                _stored_text(entry.head_hash),
                _stored_text(entry.audit_hash),
                reason_length,
            )
        )
        for value in (entry.worker_id, entry.operation_id, entry.commit_id, entry.reason):
            self._blob.extend(_encode_text(value))

    def _iter_entries(self) -> Iterator[LedgerEntry]:
        offset = 0
        sequence = 0
        while offset < len(self._blob):
            payload = self._blob[offset : offset + RECORD_SIZE]
            (
                kind_code,
                version,
                epoch,
                stored_sequence,
                update_hash_value,
                master_state_hash,
                low_precision_state_hash,
                previous_head_hash,
                head_hash,
                audit_hash_value,
                reason_length,
            ) = struct.unpack(RECORD_FORMAT, payload)
            text_offset = offset + RECORD_SIZE
            worker_id, text_offset = _decode_text(self._blob, text_offset)
            operation_id, text_offset = _decode_text(self._blob, text_offset)
            commit_id, text_offset = _decode_text(self._blob, text_offset)
            reason, text_offset = _decode_text(self._blob, text_offset)
            if len(reason.encode("utf-8")) != reason_length or stored_sequence != sequence:
                raise ValueError("corrupt compact ledger record")
            yield LedgerEntry(
                sequence=sequence,
                kind=CODE_TO_KIND[kind_code],
                version=version,
                epoch=epoch,
                worker_id=worker_id,
                operation_id=operation_id,
                commit_id=commit_id,
                reason=reason,
                update_hash=_optional_hash_text(update_hash_value, CODE_TO_KIND[kind_code]),
                master_state_hash=_optional_hash_text(master_state_hash, CODE_TO_KIND[kind_code]),
                low_precision_state_hash=_optional_hash_text(
                    low_precision_state_hash,
                    CODE_TO_KIND[kind_code],
                ),
                previous_head_hash=_head_hash_text(previous_head_hash),
                head_hash=_head_hash_text(head_hash),
                audit_hash=audit_hash_value.hex(),
            )
            sequence += 1
            offset = text_offset

    def _head_hash_for(self, entry: LedgerEntry) -> str:
        fields = {
            "kind": entry.kind,
            "version": entry.version,
            "epoch": entry.epoch,
            "worker_id": entry.worker_id,
            "operation_id": entry.operation_id,
            "commit_id": entry.commit_id,
            "update_hash": entry.update_hash,
            "master_state_hash": entry.master_state_hash,
            "low_precision_state_hash": entry.low_precision_state_hash,
            "previous_head_hash": entry.previous_head_hash,
        }
        return entry_hash(entry.previous_head_hash, fields)

    def _audit_hash_for(self, entry: LedgerEntry, previous_audit_hash: str) -> str:
        head_hash = self._head_hash_for(entry) if entry.kind == "accepted" else entry.head_hash
        if entry.kind == "rollback":
            head_hash = entry.head_hash
        fields = {
            "kind": entry.kind,
            "version": entry.version,
            "epoch": entry.epoch,
            "worker_id": entry.worker_id,
            "operation_id": entry.operation_id,
            "commit_id": entry.commit_id,
            "update_hash": entry.update_hash,
            "master_state_hash": entry.master_state_hash,
            "low_precision_state_hash": entry.low_precision_state_hash,
            "previous_head_hash": entry.previous_head_hash,
            "head_hash": head_hash,
        }
        if entry.kind != "accepted":
            fields["reason"] = entry.reason
        return audit_hash(previous_audit_hash, fields)


