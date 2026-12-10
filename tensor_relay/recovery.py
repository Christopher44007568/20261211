"""Exactly-once recovery accounting and receiver-side idempotency."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .codec import decode_float32
from .protocol import TensorFrame


@dataclass(frozen=True)
class DeliveryRecord:
    message_id: str
    session_id: str
    link_id: str
    batch_id: int
    boundary_id: int
    attempt: int
    payload_bytes: int
    raw_bytes: int
    checksum: str
    committed_at_ns: int


@dataclass
class ReceivedTensor:
    message_id: str
    tensor: np.ndarray
    record: DeliveryRecord
    duplicate: bool


class RecoveryLedger:
    """Append-only unique delivery ledger.

    A message is committed only on its first successful receiver handling.
    Retries and duplicate acknowledgements are audited separately and do not
    add another :class:`DeliveryRecord`.
    """

    def __init__(self) -> None:
        self.records: list[DeliveryRecord] = []
        self._committed: dict[str, DeliveryRecord] = {}
        self.duplicate_events: list[dict[str, Any]] = []

    def commit(self, frame: TensorFrame) -> tuple[DeliveryRecord, bool]:
        existing = self._committed.get(frame.message_id)
        if existing is not None:
            self.duplicate_events.append(
                {
                    "message_id": frame.message_id,
                    "attempt": frame.attempt,
                    "at_ns": time.time_ns(),
                }
            )
            return existing, True

        record = DeliveryRecord(
            message_id=frame.message_id,
            session_id=frame.session_id,
            link_id=frame.link_id,
            batch_id=frame.batch_id,
            boundary_id=frame.boundary_id,
            attempt=frame.attempt,
            payload_bytes=len(frame.payload),
            raw_bytes=frame.raw_bytes,
            checksum=frame.checksum,
            committed_at_ns=time.time_ns(),
        )
        self.records.append(record)
        self._committed[frame.message_id] = record
        return record, False

    @property
    def unique_count(self) -> int:
        return len(self.records)

    @property
    def duplicate_count(self) -> int:
        return len(self.duplicate_events)

    def committed_message_ids(self) -> set[str]:
        return set(self._committed)

    def records_for_session(self, session_id: str) -> list[DeliveryRecord]:
        return [record for record in self.records if record.session_id == session_id]

    def record_bytes(self, session_id: str | None = None) -> int:
        """Conservative retained-record size including JSONL framing."""

        records = self.records
        if session_id is not None:
            records = self.records_for_session(session_id)
        total = 0
        for record in records:
            line = json.dumps(asdict(record), sort_keys=True, separators=(",", ":"))
            total += len(line.encode("utf-8")) + 1
        return total

    def write_jsonl(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            for record in self.records:
                handle.write(json.dumps(asdict(record), sort_keys=True) + "\n")
            for event in self.duplicate_events:
                handle.write(
                    json.dumps({"duplicate_attempt": event}, sort_keys=True) + "\n"
                )
        return path

    @classmethod
    def read_jsonl(cls, path: str | Path) -> "RecoveryLedger":
        """Reload committed records and prove the ledger is durable/portable."""

        ledger = cls()
        with Path(path).open("r", encoding="utf-8") as handle:
            for line in handle:
                event = json.loads(line)
                if "message_id" not in event:
                    if "duplicate_attempt" in event:
                        ledger.duplicate_events.append(event["duplicate_attempt"])
                    continue
                record = DeliveryRecord(**event)
                ledger.records.append(record)
                ledger._committed[record.message_id] = record
        return ledger


class IdempotentReceiver:
    """Decodes frames and applies exactly-once ledger accounting."""

    def __init__(self, ledger: RecoveryLedger) -> None:
        self.ledger = ledger
        self._cache: dict[str, np.ndarray] = {}

    def receive(self, frame: TensorFrame) -> ReceivedTensor:
        expected_checksum = hashlib.sha256(frame.payload).hexdigest()
        if expected_checksum != frame.checksum:
            from .protocol import ChecksumError

            raise ChecksumError(f"checksum mismatch for {frame.message_id}")

        existing_record = self.ledger._committed.get(frame.message_id)
        if existing_record is not None:
            record, duplicate = self.ledger.commit(frame)
            tensor = self._cache[frame.message_id]
            return ReceivedTensor(
                message_id=frame.message_id,
                tensor=tensor,
                record=record,
                duplicate=duplicate,
            )

        tensor = decode_float32(frame.payload)
        record, duplicate = self.ledger.commit(frame)
        self._cache[frame.message_id] = tensor
        return ReceivedTensor(
            message_id=frame.message_id,
            tensor=tensor,
            record=record,
            duplicate=duplicate,
        )

    def release(self, message_id: str) -> None:
        """Drop the decoded receiver cache after the application consumes it."""

        self._cache.pop(message_id, None)
