"""Read-only MaxMind DB reader backed by a memory map."""

from __future__ import annotations

import ipaddress
import marshal
import mmap
import os
import sys
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Iterator

from .const import mode_name
from .decoder import Decoder
from .errors import (
    CorruptPointerError,
    CorruptTreeError,
    CycleError,
    InvalidDatabaseError,
    MMDBError,
    ReaderClosedError,
)
from .model import LookupResult, PathStep, PointerStep

_METADATA_MARKER = b"\xab\xcd\xefMaxMind.com"
_MAX_METADATA_SIZE = 128 * 1024
_DATA_SEPARATOR_SIZE = 16


@dataclass(frozen=True)
class Metadata:
    binary_format_major_version: int
    binary_format_minor_version: int
    build_epoch: int
    database_type: str
    description: dict[str, str]
    ip_version: int
    languages: list[str]
    node_count: int
    record_size: int

    @property
    def node_byte_size(self) -> int:
        return self.record_size // 4

    @property
    def search_tree_size(self) -> int:
        return self.node_count * self.record_size // 4

    def to_dict(self) -> dict[str, Any]:
        return {
            "binary_format_major_version": self.binary_format_major_version,
            "binary_format_minor_version": self.binary_format_minor_version,
            "build_epoch": self.build_epoch,
            "database_type": self.database_type,
            "description": dict(self.description),
            "ip_version": self.ip_version,
            "languages": list(self.languages),
            "node_count": self.node_count,
            "record_size": self.record_size,
        }


class Reader:
    """Exact MaxMind DB lookup reader.

    Files are mapped read-only.  The reader retains only metadata, a few
    integers, and the IPv4 start node; it never copies the search tree or data
    section.  Lookup results are decoded on demand.
    """

    _METADATA_START_MARKER = _METADATA_MARKER
    _DATA_SECTION_SEPARATOR_SIZE = _DATA_SEPARATOR_SIZE

    def __init__(
        self,
        database: str | bytes | os.PathLike[str] | Any,
        *,
        mode: str | int = "auto",
        max_values: int = 1 << 16,
        max_depth: int = 512,
        max_payload: int = 1 << 21,
        detect_tree_cycles: bool = True,
        record_cache: bool = True,
        cache_fraction: float = 0.5,
        max_cache_entries: int = 256,
        address_cache: bool = True,
        max_address_cache_entries: int = 1024,
    ) -> None:
        self._closed = True
        self._buffer: bytes | bytearray | memoryview | mmap.mmap | None = None
        self._file: Any = None
        self._mmap: mmap.mmap | None = None
        self._owns_buffer = False
        self._buffer_size = 0
        self._source_name = "<memory>"
        self._max_values = int(max_values)
        self._max_depth = int(max_depth)
        self._max_payload = int(max_payload)
        self._detect_tree_cycles = bool(detect_tree_cycles)
        self._record_cache_enabled = bool(record_cache)
        self._cache_fraction = min(max(float(cache_fraction), 0.0), 0.95)
        self._max_cache_entries = max(0, int(max_cache_entries))
        self._record_cache: OrderedDict[
            int, tuple[bytes, tuple[tuple[int, int, int], ...]]
        ] = OrderedDict()
        self._record_cache_bytes = 0
        self._record_cache_budget = 0
        self._address_cache_enabled = bool(address_cache)
        self._max_address_cache_entries = max(0, int(max_address_cache_entries))
        self._address_cache: OrderedDict[
            bytes, tuple[int, int | None, int | None]
        ] = OrderedDict()

        self._load_buffer(database, mode)
        try:
            self._open()
        except BaseException:
            self.close()
            raise
        self._closed = False

    def _load_buffer(self, database: Any, mode: str | int) -> None:
        selected_mode = mode_name(mode)

        is_path = isinstance(database, (str, os.PathLike))
        if isinstance(database, bytes):
            try:
                is_path = os.path.exists(database)
            except (OSError, ValueError):
                is_path = False
        if is_path:
            path = os.fspath(database)
            self._source_name = os.fsdecode(path)
            handle = open(path, "rb")
            try:
                size = os.fstat(handle.fileno()).st_size
                if size and selected_mode in ("auto", "mmap"):
                    mapping = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)
                    self._buffer = mapping
                    self._mmap = mapping
                    self._buffer_size = len(mapping)
                    self._owns_buffer = True
                    self._file = handle
                    handle = None
                    return
                data = handle.read()
                self._buffer = data
                self._buffer_size = len(data)
            finally:
                if handle is not None:
                    handle.close()
            return

        if isinstance(database, memoryview):
            if database.format in ("B", "b") and database.contiguous:
                owner = database.obj
                try:
                    if len(owner) == database.nbytes:
                        database = owner
                except TypeError:
                    pass
            if isinstance(database, memoryview):
                database = database.tobytes()

        if isinstance(database, (bytes, bytearray)):
            self._buffer = database
            self._buffer_size = len(database)
            return

        if isinstance(database, mmap.mmap):
            self._buffer = database
            self._buffer_size = len(database)
            self._source_name = "<mmap>"
            return

        read = getattr(database, "read", None)
        if callable(read):
            data = read()
            if not isinstance(data, (bytes, bytearray, memoryview)):
                raise TypeError("file object must return bytes, not text")
            self._buffer = bytes(data)
            self._buffer_size = len(self._buffer)
            self._source_name = str(getattr(database, "name", "<file>"))
            return

        raise TypeError(
            "database must be a path, bytes-like object, mmap, or binary file object"
        )

    def _open(self) -> None:
        if self._buffer is None:
            raise InvalidDatabaseError("database buffer is unavailable", 0)
        size = self._buffer_size
        start = max(0, size - _MAX_METADATA_SIZE)
        marker = self._rfind(_METADATA_MARKER, start)
        if marker < 0:
            raise InvalidDatabaseError(
                "metadata marker not found in the last 128 KiB",
                start,
                code="metadata_not_found",
            )
        if marker + len(_METADATA_MARKER) > size:
            raise InvalidDatabaseError(
                "metadata marker is truncated",
                marker,
                code="truncated_metadata",
            )

        metadata_start = marker + len(_METADATA_MARKER)
        metadata_decoder = Decoder(
            self._buffer,
            metadata_start,
            data_end=size,
            reject_duplicate_keys=True,
        )
        values, _ = metadata_decoder.decode(0)
        if not isinstance(values, dict):
            raise InvalidDatabaseError(
                "metadata must be a map", metadata_start, code="bad_metadata"
            )
        metadata = self._validate_metadata(values, metadata_start)
        self._metadata = metadata
        self._record_size = metadata.record_size
        self._node_count = metadata.node_count
        self._node_size = metadata.node_byte_size
        self._ip_version = metadata.ip_version
        self._search_tree_size = metadata.search_tree_size
        self._data_start = self._search_tree_size + _DATA_SEPARATOR_SIZE
        self._data_end = marker
        self._pointer_base = self._search_tree_size - self._node_count

        if self._data_start > size:
            raise InvalidDatabaseError(
                "the search tree extends past the end of the file",
                min(size, self._search_tree_size),
                code="search_tree_out_of_bounds",
            )
        if self._data_start > self._data_end:
            raise InvalidDatabaseError(
                "the search tree extends into the metadata section",
                self._search_tree_size,
                code="search_tree_out_of_bounds",
            )

        self._decoder = Decoder(
            self._buffer,
            self._data_start,
            data_end=self._data_end,
        )
        self._record_cache_budget = (
            int(self.data_section_size * self._cache_fraction)
            if self._record_cache_enabled
            else 0
        )
        self._address_bits = 128 if self._ip_version == 6 else 32
        self._ipv4_start = 0
        self._ipv4_start_offset: int | None = None
        if self._ip_version == 6:
            node = 0
            offset = 0
            for _ in range(96):
                if node >= self._node_count:
                    break
                node, offset = self._read_record(node, 0)
            self._ipv4_start = node
            self._ipv4_start_offset = offset

    def _rfind(self, needle: bytes, start: int) -> int:
        buffer = self._buffer
        if buffer is None:
            return -1
        rfind = getattr(buffer, "rfind", None)
        if rfind is not None:
            return rfind(needle, start)
        tail = bytes(buffer[start:])
        relative = tail.rfind(needle)
        return -1 if relative < 0 else start + relative

    def _validate_metadata(
        self, values: dict[str, Any], metadata_start: int
    ) -> Metadata:
        def require(name: str, typ: type) -> Any:
            if name not in values or type(values[name]) is not typ:
                raise InvalidDatabaseError(
                    f"metadata field {name!r} is missing or has the wrong type",
                    metadata_start,
                    code="bad_metadata",
                )
            return values[name]

        node_count = require("node_count", int)
        record_size = require("record_size", int)
        ip_version = require("ip_version", int)
        database_type = require("database_type", str)
        major = require("binary_format_major_version", int)
        minor = require("binary_format_minor_version", int)
        build_epoch = values.get("build_epoch", 0)
        if type(build_epoch) is not int:
            raise InvalidDatabaseError(
                "metadata field 'build_epoch' has the wrong type",
                metadata_start,
                code="bad_metadata",
            )
        description = values.get("description", {})
        languages = values.get("languages", [])
        if not isinstance(description, dict) or any(
            type(k) is not str or type(v) is not str
            for k, v in description.items()
        ):
            raise InvalidDatabaseError(
                "metadata field 'description' must map strings to strings",
                metadata_start,
                code="bad_metadata",
            )
        if not isinstance(languages, list) or any(
            type(v) is not str for v in languages
        ):
            raise InvalidDatabaseError(
                "metadata field 'languages' must be an array of strings",
                metadata_start,
                code="bad_metadata",
            )
        if major != 2:
            raise InvalidDatabaseError(
                f"unsupported binary format major version {major}",
                metadata_start,
                code="unsupported_version",
            )
        if record_size not in (24, 28, 32):
            raise InvalidDatabaseError(
                f"unsupported record size {record_size}",
                metadata_start,
                code="bad_record_size",
            )
        if ip_version not in (4, 6):
            raise InvalidDatabaseError(
                f"invalid ip_version {ip_version}",
                metadata_start,
                code="bad_ip_version",
            )
        if not 0 <= node_count < 1 << 32:
            raise InvalidDatabaseError(
                f"node_count {node_count} is out of range",
                metadata_start,
                code="bad_node_count",
            )
        if build_epoch < 0 or build_epoch >= 1 << 64:
            raise InvalidDatabaseError(
                f"build_epoch {build_epoch} is out of range",
                metadata_start,
                code="bad_build_epoch",
            )
        return Metadata(
            binary_format_major_version=major,
            binary_format_minor_version=minor,
            build_epoch=build_epoch,
            database_type=database_type,
            description=dict(description),
            ip_version=ip_version,
            languages=list(languages),
            node_count=node_count,
            record_size=record_size,
        )

    def metadata(self) -> Metadata:
        """Return a snapshot of the database metadata."""
        info = self._metadata
        return Metadata(
            binary_format_major_version=info.binary_format_major_version,
            binary_format_minor_version=info.binary_format_minor_version,
            build_epoch=info.build_epoch,
            database_type=info.database_type,
            description=dict(info.description),
            ip_version=info.ip_version,
            languages=list(info.languages),
            node_count=info.node_count,
            record_size=info.record_size,
        )

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def ip_version(self) -> int:
        return self._ip_version

    @property
    def node_count(self) -> int:
        return self._node_count

    @property
    def record_size(self) -> int:
        return self._record_size

    @property
    def search_tree_size(self) -> int:
        return self._search_tree_size

    @property
    def data_start(self) -> int:
        return self._data_start

    @property
    def data_end(self) -> int:
        return self._data_end

    @property
    def data_section_size(self) -> int:
        return self._data_end - self._data_start

    @property
    def ipv4_start_node(self) -> int:
        return self._ipv4_start

    @property
    def auxiliary_bytes(self) -> int:
        """Approximate retained bytes outside the mapped database buffer."""
        objects = (
            self,
            self._metadata,
            self._metadata.description,
            self._metadata.languages,
            self._decoder,
            self._source_name,
        )
        return sum(sys.getsizeof(item) for item in objects)

    @property
    def auxiliary_ratio(self) -> float:
        size = self.data_section_size
        if size <= 0:
            return 0.0
        return self.auxiliary_bytes / size

    def stats(self) -> dict[str, Any]:
        return {
            "source": self._source_name,
            "file_size": self._buffer_size,
            "ip_version": self._ip_version,
            "record_size": self._record_size,
            "node_count": self._node_count,
            "search_tree_size": self._search_tree_size,
            "data_start": self._data_start,
            "data_end": self._data_end,
            "data_section_size": self.data_section_size,
            "ipv4_start_node": self._ipv4_start,
            "auxiliary_bytes": self.auxiliary_bytes,
            "auxiliary_ratio": self.auxiliary_ratio,
            "record_cache_entries": len(self._record_cache),
            "record_cache_bytes": self._record_cache_bytes,
            "record_cache_budget": self._record_cache_budget,
            "address_cache_entries": len(self._address_cache),
            "mmap": self._mmap is not None,
        }

    def _read_record(self, node: int, bit: int) -> tuple[int, int]:
        """Return ``(record_value, absolute_record_offset)``."""
        buf = self._buffer
        if self._record_size == 24:
            offset = node * 6 + bit * 3
            return (
                (buf[offset] << 16) | (buf[offset + 1] << 8) | buf[offset + 2],
                offset,
            )
        if self._record_size == 28:
            base = node * 7
            if bit:
                offset = base + 3
                value = int.from_bytes(buf[offset : offset + 4], "big")
                return value & 0x0FFFFFFF, offset
            offset = base
            value = int.from_bytes(buf[offset : offset + 4], "big")
            return (value >> 8) | ((value & 0xF0) << 20), offset
        offset = node * 8 + bit * 4
        return (
            (buf[offset] << 24)
            | (buf[offset + 1] << 16)
            | (buf[offset + 2] << 8)
            | buf[offset + 3],
            offset,
        )

    def _parse_address(
        self, ip_address: str | ipaddress.IPv4Address | ipaddress.IPv6Address | bytes
    ) -> tuple[str, int, bytes]:
        if isinstance(ip_address, str):
            address = ipaddress.ip_address(ip_address)
        elif isinstance(ip_address, (ipaddress.IPv4Address, ipaddress.IPv6Address)):
            address = ip_address
        elif isinstance(ip_address, (bytes, bytearray, memoryview)):
            raw = bytes(ip_address)
            if len(raw) == 4:
                address = ipaddress.IPv4Address(raw)
            elif len(raw) == 16:
                address = ipaddress.IPv6Address(raw)
            else:
                raise ValueError("packed IP address must be 4 or 16 bytes")
        else:
            raise TypeError("IP address must be a string or ipaddress object")

        if address.version == 6 and self._ip_version == 4:
            raise ValueError(
                f"Error looking up {ip_address}. You attempted to look up an "
                "IPv6 address in an IPv4-only database."
            )
        return str(address), address.version, address.packed

    def _ensure_open(self) -> None:
        if self._closed:
            raise ReaderClosedError("reader is closed")

    def get(
        self,
        ip_address: str | ipaddress.IPv4Address | ipaddress.IPv6Address | bytes,
    ) -> Any:
        return self.get_with_prefix_len(ip_address)[0]

    def get_with_prefix_len(
        self,
        ip_address: str | ipaddress.IPv4Address | ipaddress.IPv6Address | bytes,
    ) -> tuple[Any, int]:
        self._ensure_open()
        text, version, packed = self._parse_address(ip_address)
        cached = (
            self._address_cache.get(packed)
            if self._address_cache_enabled
            else None
        )
        if cached is not None:
            self._address_cache.move_to_end(packed)
            prefix, _data_pointer, data_offset = cached
            record = (
                None if data_offset is None else self._decode_record(data_offset)
            )
            return record, prefix
        if version == 4 and self._ip_version == 6:
            node = self._ipv4_start
            bits = 32
        else:
            node = 0
            bits = 128 if version == 6 else 32
        record, prefix, data_pointer, data_offset, _, _ = self._find(
            packed, bits, node, trace=False
        )
        if self._address_cache_enabled and self._max_address_cache_entries:
            self._address_cache[packed] = (prefix, data_pointer, data_offset)
            self._address_cache.move_to_end(packed)
            while len(self._address_cache) > self._max_address_cache_entries:
                self._address_cache.popitem(last=False)
        return record, prefix

    def lookup(
        self,
        ip_address: str | ipaddress.IPv4Address | ipaddress.IPv6Address | bytes,
        *,
        raise_on_error: bool = True,
    ) -> Any:
        if raise_on_error:
            return self.get(ip_address)
        result = self.try_lookup(ip_address)
        return result.record

    def try_lookup(
        self,
        ip_address: str | ipaddress.IPv4Address | ipaddress.IPv6Address | bytes,
    ) -> LookupResult:
        return self.lookup_trace(ip_address, raise_on_error=False)

    def lookup_trace(
        self,
        ip_address: str | ipaddress.IPv4Address | ipaddress.IPv6Address | bytes,
        *,
        raise_on_error: bool = True,
        from_root: bool = True,
    ) -> LookupResult:
        self._ensure_open()
        text, version, packed = self._parse_address(ip_address)
        traversal_packed = packed
        if version == 4 and self._ip_version == 6:
            if from_root:
                node = 0
                start_offset = 0
                bits = 128
                prefix_adjust = 96
                traversal_packed = b"\x00" * 12 + packed
            else:
                node = self._ipv4_start
                start_offset = self._ipv4_start_offset or 0
                bits = 32
                prefix_adjust = 0
        else:
            node = 0
            start_offset = 0
            bits = 128 if version == 6 else 32
            prefix_adjust = 0
        result = LookupResult(address=text, version=version)
        result.path = []
        result.pointers = []
        try:
            (
                record,
                prefix,
                data_pointer,
                data_offset,
                path,
                pointers,
            ) = self._find(
                traversal_packed,
                bits,
                node,
                trace=True,
                start_offset=start_offset,
            )
        except MMDBError as exc:
            result.error = exc
            result.path = list(getattr(exc, "steps", ()))
            result.pointers = list(getattr(exc, "pointers", ()))
            if hasattr(exc, "prefix"):
                result.prefix_len = max(0, exc.prefix - prefix_adjust)
            if raise_on_error:
                raise
            return result
        result.record = record
        result.found = data_pointer is not None
        result.prefix_len = max(0, prefix - prefix_adjust)
        result.data_pointer = data_pointer
        result.data_offset = data_offset
        result.path = path
        result.pointers = pointers
        return result

    def _find(
        self,
        packed: bytes,
        bits: int,
        start_node: int,
        *,
        trace: bool,
        start_offset: int = 0,
    ) -> tuple[
        Any,
        int,
        int | None,
        int | None,
        list[PathStep],
        list[PointerStep],
    ]:
        node_count = self._node_count
        data_start = self._data_start
        data_end = self._data_end
        tree_size = self._search_tree_size
        node = start_node
        prefix = 0
        last_offset = start_offset
        path: list[PathStep] = []
        pointers: list[PointerStep] = []
        seen: set[int] | None = set() if self._detect_tree_cycles else None
        data_pointer: int | None = None
        data_offset: int | None = None

        for depth in range(bits):
            if node >= node_count:
                break
            if seen is not None:
                if node in seen:
                    exc = CycleError(
                        f"search tree cycle at node {node}",
                        last_offset,
                    )
                    self._annotate_error(exc, path, pointers, prefix)
                    raise exc
                seen.add(node)
            bit = 1 & (packed[depth >> 3] >> (7 - (depth & 7)))
            value, record_offset = self._read_record(node, bit)
            last_offset = record_offset
            prefix = depth + 1

            if value < node_count:
                kind = "node"
                next_data = None
            elif value == node_count:
                kind = "empty"
                next_data = None
            elif value < node_count + _DATA_SEPARATOR_SIZE:
                kind = "reserved"
                next_data = None
            else:
                kind = "data"
                data_pointer = value
                data_offset = (value - node_count) + tree_size
                next_data = data_offset

            if trace:
                path.append(
                    PathStep(
                        depth=depth,
                        bit=bit,
                        node=node,
                        record_offset=record_offset,
                        record_value=value,
                        kind=kind,
                        next_node=value if kind == "node" else None,
                        data_offset=next_data,
                    )
                )

            if kind == "reserved":
                exc = CorruptPointerError(
                    f"record at offset {record_offset} contains reserved value "
                    f"{value} (node_count={node_count})",
                    record_offset,
                )
                self._annotate_error(exc, path, pointers, prefix)
                raise exc
            if kind == "data":
                if data_offset is None or not data_start <= data_offset < data_end:
                    exc = CorruptPointerError(
                        f"record at offset {record_offset} points outside the "
                        f"data section: {data_offset}",
                        record_offset,
                    )
                    self._annotate_error(exc, path, pointers, prefix)
                    raise exc
                break
            node = value
            if kind == "empty":
                break

        if data_pointer is None:
            if node == node_count:
                return None, prefix, None, None, path, pointers
            if node > node_count:
                if node < node_count + _DATA_SEPARATOR_SIZE:
                    exc = CorruptPointerError(
                        f"search tree ended at reserved pointer {node}",
                        last_offset,
                    )
                    self._annotate_error(exc, path, pointers, prefix)
                    raise exc
                data_pointer = node
                data_offset = (node - node_count) + tree_size
                if not data_start <= data_offset < data_end:
                    exc = CorruptPointerError(
                        f"search tree pointer {node} resolves outside the data "
                        f"section: {data_offset}",
                        last_offset,
                    )
                    self._annotate_error(exc, path, pointers, prefix)
                    raise exc
            else:
                exc = CorruptTreeError(
                    f"search tree node {node} remains at full address depth {bits}",
                    last_offset,
                )
                self._annotate_error(exc, path, pointers, prefix)
                raise exc

        assert data_offset is not None
        decoded_pointers: list[PointerStep] = []
        try:
            record = self._decode_record(data_offset, decoded_pointers)
        except MMDBError as exc:
            self._annotate_error(exc, path, decoded_pointers, prefix)
            raise
        pointers = decoded_pointers
        return record, prefix, data_pointer, data_offset, path, pointers

    @staticmethod
    def _annotate_error(
        exc: MMDBError,
        path: list[PathStep],
        pointers: list[PointerStep],
        prefix: int,
    ) -> None:
        offsets = tuple(step.record_offset for step in path)
        if not offsets and exc.offset is not None:
            offsets = (exc.offset,)
        if offsets:
            exc.path = offsets
        exc.steps = list(path)  # type: ignore[attr-defined]
        exc.pointers = list(pointers)  # type: ignore[attr-defined]
        exc.prefix = prefix  # type: ignore[attr-defined]

    def _decode_record(
        self,
        data_offset: int,
        pointers: list[PointerStep] | None = None,
    ) -> Any:
        key = data_offset
        cache = self._record_cache
        cached = cache.get(key)
        if cached is not None:
            cache.move_to_end(key)
            blob, pointer_tuples = cached
            if pointers is not None:
                pointers.extend(
                    PointerStep(control, target, depth)
                    for control, target, depth in pointer_tuples
                )
            return marshal.loads(blob)

        trace: list[PointerStep] | None = [] if self._record_cache_enabled else pointers
        record, _ = self._decoder.decode(
            data_offset - self._data_start,
            trace=trace,
        )
        if trace is not pointers and pointers is not None:
            pointers.extend(trace)
        if self._record_cache_enabled and self._record_cache_budget > 0:
            if self._estimate_marshal_size(record, self._record_cache_budget) > (
                self._record_cache_budget
            ):
                return record
            try:
                blob = marshal.dumps(record)
            except (ValueError, TypeError):
                return record
            pointer_tuples = tuple(
                (step.control_offset, step.target_offset, step.depth)
                for step in (trace or ())
            )
            entry_size = len(blob)
            if entry_size <= self._record_cache_budget:
                while cache and (
                    self._record_cache_bytes + entry_size
                    > self._record_cache_budget
                    or len(cache) >= self._max_cache_entries
                ):
                    _, (old_blob, _) = cache.popitem(last=False)
                    self._record_cache_bytes -= len(old_blob)
                if len(cache) < self._max_cache_entries:
                    cache[key] = (blob, pointer_tuples)
                    self._record_cache_bytes += entry_size
        return record

    @classmethod
    def _estimate_marshal_size(cls, value: Any, limit: int) -> int:
        """Estimate a marshal payload, counting shared references per occurrence."""
        total = 0
        stack = [value]
        while stack:
            item = stack.pop()
            if type(item) is str:
                total += 1 + len(item.encode("utf-8"))
            elif type(item) in (bytes, bytearray):
                total += 1 + len(item)
            elif type(item) is bool or item is None:
                total += 1
            elif type(item) is int:
                total += 1 + max(1, (item.bit_length() + 7) // 8)
            elif type(item) is float:
                total += 9
            elif isinstance(item, dict):
                total += 1
                for key, child in item.items():
                    stack.append(key)
                    stack.append(child)
            elif isinstance(item, (list, tuple)):
                total += 1
                stack.extend(item)
            else:
                total += 1
            if total > limit:
                return total
        return total

    def __getitem__(self, ip_address: str) -> Any:
        return self.get(ip_address)

    def __iter__(self) -> Iterator[tuple[Any, Any]]:
        self._ensure_open()
        yield from self._walk_tree(0, 0, 0, set())

    def _walk_tree(
        self,
        node: int,
        depth: int,
        ip_acc: int,
        active: set[int],
    ) -> Iterator[tuple[Any, Any]]:
        node_count = self._node_count
        bits = self._address_bits
        if node > node_count:
            if node < node_count + _DATA_SEPARATOR_SIZE:
                raise CorruptPointerError(
                    f"reserved data pointer {node} in search tree",
                    max(0, self._search_tree_size - self._node_size),
                )
            offset = (node - node_count) + self._search_tree_size
            if not self._data_start <= offset < self._data_end:
                raise CorruptPointerError(
                    f"data pointer {node} resolves outside the data section",
                    offset,
                )
            record = self._decode_record(offset)
            network_int = ip_acc << (bits - depth)
            if bits == 32:
                network = ipaddress.IPv4Network((network_int, depth))
            elif depth >= 96 and network_int < 1 << 32:
                network = ipaddress.IPv4Network((network_int, depth - 96))
            else:
                network = ipaddress.IPv6Network((network_int, depth))
            yield network, record
            return
        if node == node_count:
            return
        if node < 0:
            raise CorruptTreeError(
                f"negative search tree node {node}",
                max(0, self._search_tree_size - self._node_size),
            )
        if depth >= bits or (node == 0 and depth > 0):
            raise CorruptTreeError(
                f"search tree node {node} at invalid depth {depth}",
                node * self._node_size,
            )
        if (
            node == self._ipv4_start
            and bits == 128
            and (ip_acc >> max(depth - 96, 0)) != 0
        ):
            return
        if node in active:
            raise CycleError(
                f"search tree cycle at node {node}",
                node * self._node_size,
            )
        active.add(node)
        try:
            left, _ = self._read_record(node, 0)
            yield from self._walk_tree(left, depth + 1, ip_acc << 1, active)
            right, _ = self._read_record(node, 1)
            yield from self._walk_tree(
                right, depth + 1, (ip_acc << 1) | 1, active
            )
        finally:
            active.discard(node)

    def close(self) -> None:
        if self._closed and self._buffer is None:
            return
        self._closed = True
        self._record_cache.clear()
        self._record_cache_bytes = 0
        self._address_cache.clear()
        mapping = self._mmap
        self._mmap = None
        self._buffer = None
        if mapping is not None:
            try:
                mapping.close()
            except (BufferError, OSError):
                pass
        handle = self._file
        self._file = None
        if handle is not None:
            try:
                handle.close()
            except OSError:
                pass

    def __enter__(self) -> "Reader":
        self._ensure_open()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def open_database(
    database: str | bytes | os.PathLike[str] | Any,
    mode: str | int = "auto",
    **kwargs: Any,
) -> Reader:
    """Open a MaxMind DB using the default read-only mmap reader."""
    return Reader(database, mode=mode, **kwargs)
