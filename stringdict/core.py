"""Persistent, versioned string-to-uint32 dictionary."""

from __future__ import annotations

import ctypes
import os
import tempfile
import threading
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from array import array

from ._native import IDBuffer, NativeLibraryError, StdStats, load_library


STDICT_FLAG_ACTIVE = 0x80000000

_ERR_INVALID = -1
_ERR_INTERNAL = -2
_ERR_UNKNOWN = 2
_ERR_CAPACITY = -5
_ERR_VERSION = -6


class StringDictionaryError(RuntimeError):
    """Base class for dictionary operation failures."""


class UnknownTokenError(KeyError, StringDictionaryError):
    """A lookup-only encoding encountered a missing or deleted token."""


class BufferCapacityError(StringDictionaryError):
    """A caller-owned ID buffer has fewer slots than the token count."""

    def __init__(self, message: str, *, required_count: int | None = None) -> None:
        super().__init__(message)
        self.required_count = required_count


class VersionLimitError(StringDictionaryError):
    """A record exhausted the supported lifecycle version range."""


@dataclass(frozen=True, slots=True)
class RecordInfo:
    """Immutable metadata for one content record and its stable ID."""

    identifier: int
    text: str
    version: int
    active: bool
    length: int

    @property
    def id(self) -> int:
        return self.identifier


def _token_bytes(token: str | bytes | bytearray | memoryview, encoding: str) -> bytes:
    if isinstance(token, str):
        return token.encode(encoding)
    if isinstance(token, (bytes, bytearray, memoryview)):
        return bytes(token)
    raise TypeError("token must be str, bytes, bytearray, or memoryview")


def _separator_byte(separator: str | bytes | bytearray | memoryview) -> int:
    if isinstance(separator, str):
        try:
            raw = separator.encode("ascii")
        except UnicodeEncodeError as exc:
            raise ValueError("separator must be one ASCII byte") from exc
    else:
        raw = bytes(separator)
    if len(raw) != 1:
        raise ValueError("separator must be exactly one byte")
    return raw[0]


def _map_native_error(code: int, context: str) -> Exception:
    if code == _ERR_UNKNOWN:
        return UnknownTokenError(f"unknown or inactive token during {context}")
    if code == _ERR_CAPACITY:
        return BufferCapacityError(f"output buffer is too small during {context}")
    if code == _ERR_VERSION:
        return VersionLimitError(f"version limit reached during {context}")
    return StringDictionaryError(f"native dictionary {context} failed with code {code}")


class StringDictionary:
    """A compact persistent dictionary for large token streams.

    IDs are record positions plus one and are never reused. Soft deletion keeps
    the old ID and text decodable. Re-adding the same bytes reuses the ID and
    advances the lifecycle version.
    """

    def __init__(
        self,
        expected_tokens: int = 256,
        *,
        path: str | os.PathLike[str] | None = None,
        library: ctypes.CDLL | None = None,
    ) -> None:
        if expected_tokens < 0:
            raise ValueError("expected_tokens must be non-negative")

        self._library = library if library is not None else load_library()
        self._lock = threading.RLock()
        self._closed = False
        self.path: Path | None = Path(path) if path is not None else None

        if self.path is not None and self.path.exists():
            handle = self._library.stdict_load(os.fsencode(self.path))
            if not handle:
                raise StringDictionaryError(f"cannot load dictionary snapshot: {self.path}")
            self._handle = handle
        else:
            handle = self._library.stdict_new(int(expected_tokens))
            if not handle:
                raise MemoryError("failed to allocate native string dictionary")
            self._handle = handle

    @classmethod
    def load(
        cls,
        path: str | os.PathLike[str],
        *,
        library: ctypes.CDLL | None = None,
    ) -> "StringDictionary":
        dictionary = cls.__new__(cls)
        dictionary._library = library if library is not None else load_library()
        dictionary._lock = threading.RLock()
        dictionary._closed = False
        dictionary.path = Path(path)
        dictionary._handle = dictionary._library.stdict_load(os.fsencode(dictionary.path))
        if not dictionary._handle:
            raise StringDictionaryError(f"cannot load dictionary snapshot: {dictionary.path}")
        return dictionary

    def close(self) -> None:
        with self._lock:
            if self._handle is not None and not self._closed:
                self._library.stdict_free(self._handle)
            self._handle = None
            self._closed = True

    def __enter__(self) -> "StringDictionary":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _require_open(self) -> int:
        if self._closed or self._handle is None:
            raise StringDictionaryError("StringDictionary is closed")
        return int(self._handle)

    def add(
        self,
        token: str | bytes | bytearray | memoryview,
        *,
        encoding: str = "utf-8",
    ) -> int:
        """Insert or confirm a token and return its stable ID."""
        key = _token_bytes(token, encoding)
        identifier = ctypes.c_uint32()
        version = ctypes.c_uint32()
        created = ctypes.c_int()

        with self._lock:
            handle = self._require_open()
            rc = self._library.stdict_add(
                handle,
                key,
                len(key),
                ctypes.byref(identifier),
                ctypes.byref(version),
                ctypes.byref(created),
            )
        if rc != 0:
            raise _map_native_error(rc, "add")
        return int(identifier.value)

    def encode_one(
        self,
        token: str | bytes | bytearray | memoryview,
        *,
        encoding: str = "utf-8",
    ) -> int:
        return self.add(token, encoding=encoding)

    def get_id(
        self,
        token: str | bytes | bytearray | memoryview,
        *,
        encoding: str = "utf-8",
        default: int | None = None,
        active_only: bool = False,
    ) -> int | None:
        """Return the content ID, or ``default`` when the content is unknown.

        Historical tombstone records are returned by default because their IDs
        remain valid decoding identities. Set ``active_only=True`` to exclude
        soft-deleted records.
        """
        key = _token_bytes(token, encoding)
        identifier = ctypes.c_uint32()
        version = ctypes.c_uint32()
        flags = ctypes.c_uint32()

        with self._lock:
            handle = self._require_open()
            rc = self._library.stdict_lookup(
                handle,
                key,
                len(key),
                1 if active_only else 0,
                ctypes.byref(identifier),
                ctypes.byref(version),
                ctypes.byref(flags),
            )
        if rc == 1:
            return default
        if rc != 0:
            raise _map_native_error(rc, "lookup")
        return int(identifier.value)

    def active_id(
        self,
        token: str | bytes | bytearray | memoryview,
        *,
        encoding: str = "utf-8",
        default: int | None = None,
    ) -> int | None:
        return self.get_id(token, encoding=encoding, default=default, active_only=True)

    def __contains__(self, token: object) -> bool:
        if not isinstance(token, (str, bytes, bytearray, memoryview)):
            return False
        return self.active_id(token) is not None

    def delete(
        self,
        token: str | bytes | bytearray | memoryview,
        *,
        encoding: str = "utf-8",
    ) -> bool:
        """Soft-delete an active token. Return whether the state changed."""
        key = _token_bytes(token, encoding)
        changed = ctypes.c_int()
        with self._lock:
            handle = self._require_open()
            rc = self._library.stdict_delete(
                handle, key, len(key), ctypes.byref(changed)
            )
        if rc == 1:
            return False
        if rc != 0:
            raise _map_native_error(rc, "delete")
        return bool(changed.value)

    remove = delete

    def _record_fields(self, identifier: int) -> tuple[bytes, int, int]:
        data_pointer = ctypes.c_void_p()
        length = ctypes.c_uint32()
        version = ctypes.c_uint32()
        flags = ctypes.c_uint32()

        with self._lock:
            handle = self._require_open()
            rc = self._library.stdict_get_text(
                handle,
                int(identifier),
                ctypes.byref(data_pointer),
                ctypes.byref(length),
                ctypes.byref(version),
                ctypes.byref(flags),
            )
        if rc != 0:
            raise UnknownTokenError(f"unknown dictionary ID: {identifier}")
        raw = ctypes.string_at(data_pointer.value or 0, int(length.value))
        return raw, int(version.value), int(flags.value)

    def decode_bytes(self, identifier: int) -> bytes:
        raw, _, _ = self._record_fields(identifier)
        return raw

    def decode(self, identifier: int, *, encoding: str = "utf-8") -> str:
        if isinstance(identifier, Iterable) and not isinstance(identifier, int):
            return [self.decode(int(item), encoding=encoding) for item in identifier]  # type: ignore[return-value]
        raw, _, _ = self._record_fields(identifier)
        return raw.decode(encoding)

    def decode_many(
        self,
        identifiers: Iterable[int],
        *,
        encoding: str = "utf-8",
    ) -> list[str]:
        return [self.decode(int(identifier), encoding=encoding) for identifier in identifiers]

    def record_info(
        self,
        identifier: int,
        *,
        encoding: str = "utf-8",
    ) -> RecordInfo:
        raw, version, flags = self._record_fields(identifier)
        return RecordInfo(
            identifier=int(identifier),
            text=raw.decode(encoding),
            version=version,
            active=bool(flags & STDICT_FLAG_ACTIVE),
            length=len(raw),
        )

    def __len__(self) -> int:
        with self._lock:
            return int(self._library.stdict_record_count(self._require_open()))

    def active_count(self) -> int:
        return sum(1 for record in self.iter_records() if record.active)

    def iter_records(
        self,
        *,
        encoding: str = "utf-8",
    ) -> Iterable[RecordInfo]:
        for identifier in range(1, len(self) + 1):
            yield self.record_info(identifier, encoding=encoding)

    def encode_many(
        self,
        tokens: Iterable[str | bytes | bytearray | memoryview],
        *,
        encoding: str = "utf-8",
    ) -> list[int]:
        return [self.add(token, encoding=encoding) for token in tokens]

    def encode(
        self,
        tokens: str | bytes | bytearray | memoryview | Iterable[str | bytes | bytearray | memoryview],
        *,
        encoding: str = "utf-8",
    ) -> int | list[int]:
        """Encode one token or a Python iterable of tokens."""
        if isinstance(tokens, (str, bytes, bytearray, memoryview)):
            return self.add(tokens, encoding=encoding)
        return self.encode_many(tokens, encoding=encoding)

    def count_stream_tokens(
        self,
        data: bytes | bytearray | memoryview,
        *,
        separator: str | bytes = b"\n",
        keep_empty: bool = False,
    ) -> int:
        payload = bytes(data)
        separator_byte = _separator_byte(separator)
        count = ctypes.c_size_t()
        with self._lock:
            handle = self._require_open()
            rc = self._library.stdict_count_tokens(
                payload,
                len(payload),
                separator_byte,
                1 if keep_empty else 0,
                ctypes.byref(count),
            )
        if rc != 0:
            raise _map_native_error(rc, "counting stream tokens")
        return int(count.value)

    def encode_bytes(
        self,
        data: bytes | bytearray | memoryview,
        *,
        separator: str | bytes = b"\n",
        create: bool = True,
        keep_empty: bool = False,
    ) -> IDBuffer:
        """Encode a one-byte-delimited byte stream into owned IDs."""
        payload = bytes(data)
        separator_byte = _separator_byte(separator)
        with self._lock:
            handle = self._require_open()
            pointer = self._library.stdict_encode_stream_alloc(
                handle,
                payload,
                len(payload),
                separator_byte,
                1 if create else 0,
                1 if keep_empty else 0,
            )
            if not pointer:
                rc = int(self._library.stdict_last_error())
                raise _map_native_error(rc, "stream encoding")
            return IDBuffer(self._library, pointer)

    def encode_bytes_array(
        self,
        data: bytes | bytearray | memoryview,
        **kwargs: Any,
    ) -> array:
        with self.encode_bytes(data, **kwargs) as buffer:
            return buffer.as_array()

    def encode_into(
        self,
        data: bytes | bytearray | memoryview,
        output: array | ctypes.Array,
        *,
        separator: str | bytes = b"\n",
        create: bool = True,
        keep_empty: bool = False,
        compute_checksum: bool = False,
    ) -> tuple[int, int | None]:
        """Encode a stream into a caller-owned ``array('I')`` or uint32 array.

        Returns ``(token_count, checksum)``. The output buffer must contain at
        least one uint32 slot per returned token.
        """
        payload = bytes(data)
        separator_byte = _separator_byte(separator)

        if isinstance(output, array):
            if output.typecode != "I" or output.itemsize != ctypes.sizeof(ctypes.c_uint32):
                raise TypeError("array output must use typecode 'I' and 4-byte unsigned ints")
            output_address, output_capacity = output.buffer_info()
        elif isinstance(output, ctypes.Array):
            if output._type_ is not ctypes.c_uint32:  # type: ignore[attr-defined]
                raise TypeError("ctypes output must be an array of c_uint32")
            output_address = ctypes.addressof(output)
            output_capacity = len(output)
        else:
            raise TypeError("output must be array('I') or a ctypes c_uint32 array")

        count = ctypes.c_size_t()
        checksum = ctypes.c_uint64()
        checksum_pointer = ctypes.byref(checksum) if compute_checksum else None

        with self._lock:
            handle = self._require_open()
            rc = self._library.stdict_encode_stream_into(
                handle,
                payload,
                len(payload),
                separator_byte,
                1 if create else 0,
                1 if keep_empty else 0,
                int(output_address),
                int(output_capacity),
                ctypes.byref(count),
                checksum_pointer,
            )

        if rc == _ERR_CAPACITY:
            required_count = int(count.value)
            try:
                required_count = self.count_stream_tokens(
                    payload,
                    separator=separator,
                    keep_empty=keep_empty,
                )
            except StringDictionaryError:
                pass
            raise BufferCapacityError(
                f"output capacity {output_capacity} is smaller than token count {count.value}",
                required_count=required_count,
            )
        if rc != 0:
            raise _map_native_error(rc, "encode_into")
        return int(count.value), int(checksum.value) if compute_checksum else None

    def save(self, path: str | os.PathLike[str] | None = None) -> Path:
        """Atomically persist all records, versions, flags, and text pool."""
        target = Path(path) if path is not None else self.path
        if target is None:
            raise ValueError("save requires a path or a dictionary path")
        target.parent.mkdir(parents=True, exist_ok=True)

        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{target.name}.", suffix=".tmp", dir=target.parent
        )
        os.close(descriptor)
        temporary = Path(temporary_name)
        try:
            with self._lock:
                handle = self._require_open()
                rc = self._library.stdict_save(handle, os.fsencode(temporary))
            if rc != 0:
                raise StringDictionaryError(f"native save failed with code {rc}")
            os.replace(temporary, target)
            directory_descriptor = os.open(target.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory_descriptor)
            finally:
                os.close(directory_descriptor)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise

        self.path = target
        return target

    def memory_stats(self) -> dict[str, int]:
        stats = StdStats()
        with self._lock:
            handle = self._require_open()
            rc = self._library.stdict_stats(handle, ctypes.byref(stats))
        if rc != 0:
            raise StringDictionaryError(f"memory stats failed with code {rc}")
        return {
            "struct_bytes": int(stats.struct_bytes),
            "table_bytes": int(stats.table_bytes),
            "record_bytes": int(stats.record_bytes),
            "pool_capacity_bytes": int(stats.pool_capacity_bytes),
            "allocated_bytes": int(stats.allocated_bytes),
            "pool_used_bytes": int(stats.pool_used),
            "table_capacity": int(stats.table_capacity),
            "record_count": int(stats.record_count),
            "record_capacity": int(stats.record_capacity),
            "pool_capacity": int(stats.pool_capacity),
            "format_version": int(stats.format_version),
        }

    def memory_ratio(self, original_bytes: int) -> float:
        if original_bytes <= 0:
            raise ValueError("original_bytes must be positive")
        return self.memory_stats()["allocated_bytes"] / int(original_bytes)

    def __repr__(self) -> str:
        return f"StringDictionary(records={len(self)}, path={self.path!r})"


TokenDictionary = StringDictionary
StringDict = StringDictionary
Dictionary = StringDictionary
