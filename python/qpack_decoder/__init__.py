"""Standalone QPACK decoder with an event-driven Python API.

The implementation is a zero-dependency C11 library exposed through ctypes.
The Python API mirrors the blocking/resume/cancel flow used by QPACK decoders.
"""

from __future__ import annotations

import ctypes
from collections.abc import Sequence

from .native import (
    QPACK_BLOCKED,
    QPACK_ERR_BLOCKED_LIMIT,
    QPACK_ERR_ENCODER_STREAM,
    QPACK_OK,
    QpackConfig,
    QpackFieldSet,
    lib,
)

__all__ = [
    "Decoder",
    "QpackError",
    "StreamBlocked",
    "DecompressionFailed",
    "EncoderStreamError",
    "BlockedStreamsExceeded",
]


class QpackError(RuntimeError):
    """Base class for QPACK decoder failures."""

    def __init__(self, message: str, *, status: int = 0, reason: int = 0) -> None:
        super().__init__(message)
        self.status = status
        self.reason = reason


class StreamBlocked(QpackError):
    """A complete header block is waiting for encoder-stream state."""


class DecompressionFailed(QpackError):
    """A field section could not be decoded."""


class EncoderStreamError(QpackError):
    """An encoder-stream instruction was invalid."""


class BlockedStreamsExceeded(QpackError):
    """The decoder-advertised blocked-stream limit was exceeded."""


class Decoder:
    """Isolated QPACK decoder connection."""

    def __init__(
        self,
        max_table_capacity: int = 4096,
        blocked_streams: int = 16,
        *,
        max_block_bytes: int = 65536,
        max_field_section_size: int = 65536,
        memory_limit_bytes: int = 0,
    ) -> None:
        config = QpackConfig()
        lib.qpack_config_default(ctypes.byref(config))
        config.max_table_capacity = max_table_capacity
        config.max_blocked_streams = blocked_streams
        config.max_block_bytes = max_block_bytes
        config.max_field_section_bytes = max_field_section_size
        config.memory_limit_bytes = memory_limit_bytes

        self._conn = lib.qpack_conn_new(ctypes.byref(config))
        if not self._conn:
            raise MemoryError("failed to allocate QPACK decoder")
        self._blocked_required: dict[int, int] = {}

    def close(self) -> None:
        if self._conn:
            lib.qpack_conn_free(self._conn)
            self._conn = None  # type: ignore[assignment]
            self._blocked_required.clear()

    def __enter__(self) -> "Decoder":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    @property
    def memory_bytes(self) -> int:
        return int(lib.qpack_conn_memory_bytes(self._conn))

    @property
    def memory_peak_bytes(self) -> int:
        return int(lib.qpack_conn_memory_peak_bytes(self._conn))

    @property
    def insert_count(self) -> int:
        return int(lib.qpack_conn_insert_count(self._conn))

    @property
    def dynamic_table_size(self) -> int:
        return int(lib.qpack_conn_dynamic_table_size(self._conn))

    @property
    def dynamic_table_capacity(self) -> int:
        return int(lib.qpack_conn_dynamic_table_capacity(self._conn))

    @property
    def pending_count(self) -> int:
        return int(lib.qpack_conn_pending_count(self._conn))

    def _error(self) -> tuple[int, int, str, int]:
        error = lib.qpack_conn_error(self._conn).contents
        message = error.message.decode("utf-8", "replace")
        reason_name = lib.qpack_reason_name(error.reason).decode()
        status_name = lib.qpack_status_name(error.status).decode()
        return error.status, error.reason, f"{status_name}/{reason_name}: {message}", error.required_insert_count

    def _take_control(self) -> bytes:
        length = ctypes.c_size_t(0)
        buffer = ctypes.create_string_buffer(1 << 16)
        rc = lib.qpack_conn_take_decoder(
            self._conn, buffer, len(buffer), ctypes.byref(length)
        )
        if rc != QPACK_OK:
            raise QpackError("failed to read decoder instructions")
        return buffer.raw[: length.value]

    @staticmethod
    def _read_fields(field_set: QpackFieldSet) -> list[tuple[bytes, bytes]]:
        fields: list[tuple[bytes, bytes]] = []
        for index in range(field_set.count):
            field = field_set.fields[index]
            name = ctypes.string_at(field.name, field.name_len) if field.name else b""
            value = (
                ctypes.string_at(field.value, field.value_len)
                if field.value
                else b""
            )
            fields.append((bytes(name), bytes(value)))
        return fields

    def feed_encoder(self, data: bytes) -> list[int]:
        """Process encoder-stream bytes and return newly ready stream IDs."""
        rc = lib.qpack_conn_feed_encoder(self._conn, data, len(data))
        if rc == QPACK_ERR_ENCODER_STREAM or rc not in (QPACK_OK, QPACK_BLOCKED):
            status, reason, message, _ = self._error()
            raise EncoderStreamError(message, status=status, reason=reason)

        insert_count = self.insert_count
        ready = [
            stream_id
            for stream_id, required in list(self._blocked_required.items())
            if required <= insert_count
        ]
        return ready

    def feed_header(
        self, stream_id: int, data: bytes
    ) -> tuple[bytes, list[tuple[bytes, bytes]]]:
        field_set = QpackFieldSet()
        rc = lib.qpack_conn_feed_header(
            self._conn, stream_id, data, len(data), ctypes.byref(field_set)
        )
        if rc == QPACK_BLOCKED:
            _, _, _, required = self._error()
            self._blocked_required[stream_id] = required
            raise StreamBlocked(
                f"stream {stream_id} is blocked at Required Insert Count {required}"
            )
        if rc == QPACK_ERR_BLOCKED_LIMIT:
            status, reason, message, _ = self._error()
            raise BlockedStreamsExceeded(message, status=status, reason=reason)
        if rc != QPACK_OK:
            status, reason, message, _ = self._error()
            raise DecompressionFailed(message, status=status, reason=reason)

        fields = self._read_fields(field_set)
        control = self._take_control()
        self._blocked_required.pop(stream_id, None)
        return control, fields

    def resume_header(
        self, stream_id: int
    ) -> tuple[bytes, list[tuple[bytes, bytes]]]:
        field_set = QpackFieldSet()
        rc = lib.qpack_conn_resume_header(
            self._conn, stream_id, ctypes.byref(field_set)
        )
        if rc == QPACK_BLOCKED:
            _, _, _, required = self._error()
            self._blocked_required[stream_id] = required
            raise StreamBlocked(
                f"stream {stream_id} remains blocked at Required Insert Count {required}"
            )
        if rc != QPACK_OK:
            status, reason, message, _ = self._error()
            self._blocked_required.pop(stream_id, None)
            raise DecompressionFailed(message, status=status, reason=reason)

        fields = self._read_fields(field_set)
        control = self._take_control()
        self._blocked_required.pop(stream_id, None)
        return control, fields

    def cancel_stream(self, stream_id: int) -> bytes:
        rc = lib.qpack_conn_cancel_stream(self._conn, stream_id)
        if rc != QPACK_OK:
            status, reason, message, _ = self._error()
            raise QpackError(message, status=status, reason=reason)
        self._blocked_required.pop(stream_id, None)
        return self._take_control()
