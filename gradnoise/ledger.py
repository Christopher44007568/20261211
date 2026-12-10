"""Durable bounded ledger of consumed noise counters.

Each worker stream owns a strictly monotonic high-water counter. The ledger
persists a compact JSON snapshot atomically (temp file + ``os.replace`` +
directory fsync), so:

* its on-disk size stays O(number of streams) instead of growing per draw;
* a crash never leaves a torn snapshot;
* a reconnecting worker that asks to resume at or below an already consumed
  counter is rejected with :class:`LedgerError`, making noise replay
  impossible by construction.
"""

from __future__ import annotations

import json
import os
import tempfile


class LedgerError(RuntimeError):
    """Raised when a stream attempts to replay already-consumed noise."""


def _atomic_write_json(path: str, payload: dict) -> None:
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".ledger-", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
        dir_fd = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except FileNotFoundError:
            pass
        raise


class NoiseLedger:
    """Persistent per-stream high-water counters."""

    def __init__(self, path: str, counters: dict[int, int] | None = None) -> None:
        self.path = path
        self.memory_only = path == ":memory:"
        self._counters: dict[int, int] = {
            int(stream_id): int(counter)
            for stream_id, counter in (counters or {}).items()
        }

    @classmethod
    def load(cls, path: str) -> "NoiseLedger":
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        counters = {int(k): int(v) for k, v in payload["counters"].items()}
        return cls(path, counters)

    @classmethod
    def load_or_create(cls, path: str) -> "NoiseLedger":
        if os.path.exists(path):
            return cls.load(path)
        ledger = cls(path)
        ledger.persist()
        return ledger

    def high_water(self, stream_id: int) -> int:
        """Return the first not-yet-consumed counter for a stream."""
        return self._counters.get(int(stream_id), 0)

    def consume(self, stream_id: int, new_counter: int) -> None:
        """Advance a stream high-water mark, rejecting any replay."""
        stream_id = int(stream_id)
        new_counter = int(new_counter)
        previous = self._counters.get(stream_id, 0)
        if new_counter <= previous:
            raise LedgerError(
                "stream %d attempted to resume at counter %d but %d draws "
                "were already consumed"
                % (stream_id, new_counter, previous)
            )
        self._counters[stream_id] = new_counter
        self.persist()

    def assert_resumable(self, stream_id: int, counter: int) -> None:
        """Raise if ``counter`` would rewind a stream."""
        if int(counter) < self.high_water(stream_id):
            raise LedgerError(
                "stream %d cannot rewind from %d to %d"
                % (stream_id, self.high_water(stream_id), counter)
            )

    def snapshot(self) -> dict[int, int]:
        return dict(self._counters)

    def seed_counter(self, stream_id: int, counter: int) -> None:
        """Initialize a stream from durable state without consuming new noise."""
        stream_id = int(stream_id)
        counter = int(counter)
        existing = self._counters.get(stream_id)
        if existing is not None and existing != counter:
            raise LedgerError(
                "stream %d durable counter %d cannot be reseeded to %d"
                % (stream_id, existing, counter)
            )
        self._counters[stream_id] = counter

    def persist(self) -> None:
        if self.memory_only:
            return
        payload = {
            "version": 1,
            "counters": {
                str(stream_id): counter
                for stream_id, counter in sorted(self._counters.items())
            },
        }
        _atomic_write_json(self.path, payload)

    def __len__(self) -> int:
        return len(self._counters)
