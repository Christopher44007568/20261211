"""Decoder for the MaxMind DB data section.

The decoder never treats a short read as a valid prefix.  Every payload,
pointer target, control byte, and variable-length size is checked against the
declared data boundary before it is used.
"""

from __future__ import annotations

import struct
from typing import Any, MutableSequence

from .errors import (
    CorruptPointerError,
    CycleError,
    InvalidDatabaseError,
    ResourceLimitError,
    TruncatedDataError,
)
from .model import PointerStep

MAX_VALUES = 1 << 16
MAX_DEPTH = 512
MAX_PAYLOAD = 1 << 21

_POINTER_VALUE_OFFSETS = (0, 0, 2048, 526336)
_MISS = object()


class Decoder:
    """Decode values from one bounded data section.

    ``pointer_base`` is the absolute file offset of the section start.  All
    public offsets passed to :meth:`decode` are relative to that base, while
    errors and pointer traces carry absolute file offsets.
    """

    __slots__ = (
        "_buffer",
        "_data_end",
        "_pointer_base",
        "_reject_duplicate_keys",
    )

    def __init__(
        self,
        buffer: bytes | bytearray | memoryview,
        pointer_base: int = 0,
        *,
        data_end: int | None = None,
        reject_duplicate_keys: bool = False,
    ) -> None:
        self._buffer = buffer
        self._pointer_base = int(pointer_base)
        self._data_end = len(buffer) if data_end is None else int(data_end)
        self._reject_duplicate_keys = reject_duplicate_keys
        if self._pointer_base < 0:
            raise ValueError("pointer_base must be non-negative")
        if not self._pointer_base <= self._data_end <= len(buffer):
            raise ValueError("data_end must be between pointer_base and buffer size")

    @property
    def data_end(self) -> int:
        return self._data_end

    def decode(
        self,
        offset: int,
        *,
        trace: MutableSequence[PointerStep] | None = None,
    ) -> tuple[Any, int]:
        """Decode the value at relative ``offset`` and return ``(value, end)``."""
        budget = [MAX_VALUES - 1, MAX_PAYLOAD, {}]
        return self._decode(int(offset), budget, 0, False, set(), trace)

    def decode_value(
        self,
        offset: int,
        *,
        trace: MutableSequence[PointerStep] | None = None,
    ) -> Any:
        return self.decode(offset, trace=trace)[0]

    def _abs(self, relative: int) -> int:
        return self._pointer_base + relative

    def _bad(self, relative: int, message: str, code: str = "bad_data") -> None:
        raise InvalidDatabaseError(
            message, self._abs(relative), code=code
        )

    def _need(self, relative: int, length: int, what: str) -> None:
        if length < 0 or self._abs(relative) + length > self._data_end:
            raise TruncatedDataError(
                f"{what} at offset {self._abs(relative)} needs {length} byte(s) "
                f"but only {max(0, self._data_end - self._abs(relative))} remain",
                self._abs(relative),
            )

    def _size(self, size_code: int, cursor: int) -> tuple[int, int]:
        if size_code < 29:
            return size_code, cursor
        if size_code == 29:
            self._need(cursor, 1, "extended size")
            return 29 + self._buffer[self._abs(cursor)], cursor + 1
        if size_code == 30:
            self._need(cursor, 2, "extended size")
            start = self._abs(cursor)
            return 285 + int.from_bytes(
                self._buffer[start : start + 2], "big"
            ), cursor + 2
        self._need(cursor, 3, "extended size")
        start = self._abs(cursor)
        return 65821 + int.from_bytes(self._buffer[start : start + 3], "big"), cursor + 3

    def _charge_values(self, budget: list[int], count: int, relative: int) -> None:
        if count > budget[0]:
            raise ResourceLimitError(
                "the data section exceeds the maximum number of values",
                self._abs(relative),
            )
        budget[0] -= count

    def _charge_payload(self, budget: list[int], count: int, relative: int) -> None:
        if count > budget[1]:
            raise ResourceLimitError(
                "the data section exceeds the maximum payload size",
                self._abs(relative),
            )
        budget[1] -= count

    def _decode(
        self,
        offset: int,
        budget: list[int],
        depth: int,
        pointer_target: bool,
        active: set[int],
        trace: MutableSequence[PointerStep] | None,
    ) -> tuple[Any, int]:
        if offset < 0 or self._abs(offset) >= self._data_end:
            raise TruncatedDataError(
                f"data control byte at offset {self._abs(offset)} is past the "
                "data section end",
                self._abs(offset),
            )

        start = offset
        buf = self._buffer
        ctrl = buf[self._abs(offset)]
        cursor = offset + 1
        type_num = ctrl >> 5
        extended = False
        if type_num == 0:
            self._need(cursor, 1, "extended type byte")
            type_num = buf[self._abs(cursor)] + 7
            cursor += 1
            extended = True
            if type_num == 7:
                self._bad(start, "invalid extended type byte (0)")

        size_code = ctrl & 0x1F
        if type_num != 1:
            size, cursor = self._size(size_code, cursor)
        else:
            size = size_code

        if type_num == 2:
            self._charge_payload(budget, size, cursor)
            self._need(cursor, size, "UTF-8 string")
            raw = buf[self._abs(cursor) : self._abs(cursor) + size]
            try:
                value = bytes(raw).decode("utf-8")
            except UnicodeDecodeError as exc:
                raise InvalidDatabaseError(
                    "UTF-8 string is not valid UTF-8",
                    self._abs(cursor),
                    code="bad_utf8",
                ) from exc
            return value, cursor + size

        if type_num == 1:
            if pointer_target:
                self._bad(start, "a data pointer must not point to another pointer")
            return self._decode_pointer(
                start, size_code, budget, depth, active, trace
            )

        if type_num == 7:
            return self._decode_map(
                start, cursor, size, budget, depth, active, trace
            )

        if type_num == 11:
            return self._decode_array(
                start, cursor, size, budget, depth, active, trace
            )

        if type_num in (5, 6, 9, 10):
            if size > 16:
                self._bad(start, "unsigned integer payload is wider than 16 bytes")
            self._need(cursor, size, "unsigned integer")
            start_abs = self._abs(cursor)
            return (
                int.from_bytes(buf[start_abs : start_abs + size], "big")
                if size
                else 0,
                cursor + size,
            )

        if type_num == 8:
            if size > 4:
                self._bad(start, "int32 payload is wider than 4 bytes")
            self._need(cursor, size, "int32")
            start_abs = self._abs(cursor)
            if size == 0:
                return 0, cursor
            raw = bytes(buf[start_abs : start_abs + size])
            return (
                int.from_bytes(raw, "big", signed=size == 4),
                cursor + size,
            )

        if type_num == 3:
            if size != 8:
                self._bad(start, "double payload must be exactly 8 bytes")
            self._need(cursor, 8, "double")
            return struct.unpack_from(">d", buf, self._abs(cursor))[0], cursor + 8

        if type_num == 15:
            if size != 4:
                self._bad(start, "float payload must be exactly 4 bytes")
            self._need(cursor, 4, "float")
            return struct.unpack_from(">f", buf, self._abs(cursor))[0], cursor + 4

        if type_num == 4:
            self._charge_payload(budget, size, cursor)
            self._need(cursor, size, "bytes")
            start_abs = self._abs(cursor)
            return bytes(buf[start_abs : start_abs + size]), cursor + size

        if type_num == 14:
            if size > 1:
                self._bad(start, "boolean payload size must be 0 or 1")
            return size != 0, cursor

        if type_num in (12, 13):
            self._bad(start, f"deprecated data type {type_num} is not supported")
        if extended:
            self._bad(start, f"invalid extended type byte ({type_num - 7})")
        self._bad(start, f"unknown data type {type_num}")
        raise AssertionError("unreachable")

    def _decode_pointer(
        self,
        start: int,
        size_code: int,
        budget: list[int],
        depth: int,
        active: set[int],
        trace: MutableSequence[PointerStep] | None,
    ) -> tuple[Any, int]:
        pointer_size = (size_code >> 3) + 1
        payload_offset = start + 1
        self._need(payload_offset, pointer_size, "data pointer offset")
        end = payload_offset + pointer_size
        raw_abs = self._abs(payload_offset)
        pointer = int.from_bytes(
            self._buffer[raw_abs : raw_abs + pointer_size], "big"
        )
        if pointer_size < 4:
            pointer |= (size_code & 0x7) << (pointer_size << 3)
            pointer += _POINTER_VALUE_OFFSETS[pointer_size]

        target_abs = self._abs(pointer)
        if trace is not None:
            trace.append(PointerStep(self._abs(start), target_abs, depth))
        if target_abs >= self._data_end:
            raise CorruptPointerError(
                f"data pointer at offset {self._abs(start)} targets "
                f"{target_abs}, past the data section end {self._data_end}",
                self._abs(start),
            )
        if pointer in active:
            raise CycleError(
                f"data pointer at offset {self._abs(start)} points into an "
                "active container",
                self._abs(start),
            )
        if depth + 1 > MAX_DEPTH:
            raise ResourceLimitError(
                "the data section exceeds the maximum depth",
                self._abs(start),
            )

        target_ctrl = self._buffer[target_abs]
        if target_ctrl >> 5 == 1:
            raise CorruptPointerError(
                f"data pointer at offset {self._abs(start)} targets another "
                f"pointer at offset {target_abs}",
                target_abs,
            )

        memo = budget[2]
        cached = memo.get(pointer, _MISS)
        if cached is not _MISS:
            value, payload_size = cached
            if payload_size:
                self._charge_payload(budget, payload_size, start)
            return value, end
        value, _ = self._decode(
            pointer, budget, depth + 1, True, active, trace
        )
        if type(value) in (str, bytes, int, float, bool):
            if type(value) is str:
                payload_size = len(value.encode("utf-8"))
            elif type(value) is bytes:
                payload_size = len(value)
            else:
                payload_size = 0
            memo[pointer] = (value, payload_size)
        return value, end

    def _decode_array(
        self,
        start: int,
        cursor: int,
        size: int,
        budget: list[int],
        depth: int,
        active: set[int],
        trace: MutableSequence[PointerStep] | None,
    ) -> tuple[list[Any], int]:
        self._charge_values(budget, size, start)
        if depth + 1 > MAX_DEPTH:
            raise ResourceLimitError(
                "the data section exceeds the maximum depth",
                self._abs(start),
            )
        if start in active:
            raise CycleError(
                f"array at offset {self._abs(start)} contains itself",
                self._abs(start),
            )
        active.add(start)
        values: list[Any] = []
        try:
            for _ in range(size):
                value, cursor = self._decode(
                    cursor, budget, depth + 1, False, active, trace
                )
                values.append(value)
        finally:
            active.discard(start)
        return values, cursor

    def _decode_map(
        self,
        start: int,
        cursor: int,
        size: int,
        budget: list[int],
        depth: int,
        active: set[int],
        trace: MutableSequence[PointerStep] | None,
    ) -> tuple[dict[str, Any], int]:
        self._charge_values(budget, size * 2, start)
        if depth + 1 > MAX_DEPTH:
            raise ResourceLimitError(
                "the data section exceeds the maximum depth",
                self._abs(start),
            )
        if start in active:
            raise CycleError(
                f"map at offset {self._abs(start)} contains itself",
                self._abs(start),
            )
        active.add(start)
        values: dict[str, Any] = {}
        try:
            for _ in range(size):
                key_start = cursor
                key, cursor = self._decode_key(
                    cursor, budget, depth + 1, active, trace
                )
                if self._reject_duplicate_keys and key in values:
                    self._bad(
                        key_start,
                        f"duplicate map key {key!r}",
                        code="duplicate_map_key",
                    )
                value, cursor = self._decode(
                    cursor, budget, depth + 1, False, active, trace
                )
                values[key] = value
        finally:
            active.discard(start)
        return values, cursor

    def _decode_key(
        self,
        cursor: int,
        budget: list[int],
        depth: int,
        active: set[int],
        trace: MutableSequence[PointerStep] | None,
    ) -> tuple[str, int]:
        key_start = cursor
        if self._abs(cursor) >= self._data_end:
            raise TruncatedDataError(
                f"map key control byte at offset {self._abs(cursor)} is past "
                "the data section end",
                self._abs(cursor),
            )
        ctrl = self._buffer[self._abs(cursor)]
        type_num = ctrl >> 5
        next_cursor = cursor + 1

        if type_num == 1:
            size_code = ctrl & 0x1F
            pointer_size = (size_code >> 3) + 1
            self._need(next_cursor, pointer_size, "map key pointer")
            raw_abs = self._abs(next_cursor)
            pointer = int.from_bytes(
                self._buffer[raw_abs : raw_abs + pointer_size], "big"
            )
            if pointer_size < 4:
                pointer |= (size_code & 0x7) << (pointer_size << 3)
                pointer += _POINTER_VALUE_OFFSETS[pointer_size]
            after_pointer = next_cursor + pointer_size
            target_abs = self._abs(pointer)
            if target_abs >= self._data_end:
                raise CorruptPointerError(
                    f"map key pointer at offset {self._abs(cursor)} targets "
                    "past the data section end",
                    self._abs(cursor),
                )
            if trace is not None:
                trace.append(PointerStep(self._abs(cursor), target_abs, depth))
            memo = budget[2]
            cached = memo.get(pointer, _MISS)
            if cached is not _MISS:
                cached_key, payload_size = cached
                if type(cached_key) is str:
                    if payload_size:
                        self._charge_payload(budget, payload_size, cursor)
                    return cached_key, after_pointer
            key_ctrl = self._buffer[target_abs]
            if key_ctrl >> 5 == 1:
                raise CorruptPointerError(
                    f"map key pointer at offset {self._abs(cursor)} targets "
                    "another pointer",
                    target_abs,
                )
            if key_ctrl >> 5 != 2:
                raise InvalidDatabaseError(
                    f"map key at offset {self._abs(cursor)} is not a string",
                    self._abs(cursor),
                    code="non_string_map_key",
                )
            key_cursor = pointer + 1
            size, key_cursor = self._size(key_ctrl & 0x1F, key_cursor)
            self._charge_payload(budget, size, key_cursor)
            self._need(key_cursor, size, "map key string")
            key_abs = self._abs(key_cursor)
            try:
                key = self._buffer[key_abs : key_abs + size].decode("utf-8")
            except UnicodeDecodeError as exc:
                raise InvalidDatabaseError(
                    "map key is not valid UTF-8",
                    key_abs,
                    code="bad_utf8",
                ) from exc
            memo[pointer] = (key, size)
            return key, after_pointer

        if type_num == 2:
            size, next_cursor = self._size(ctrl & 0x1F, next_cursor)
            self._charge_payload(budget, size, next_cursor)
            self._need(next_cursor, size, "map key string")
            key_abs = self._abs(next_cursor)
            try:
                key = self._buffer[key_abs : key_abs + size].decode("utf-8")
            except UnicodeDecodeError as exc:
                raise InvalidDatabaseError(
                    "map key is not valid UTF-8",
                    key_abs,
                    code="bad_utf8",
                ) from exc
            return key, next_cursor + size

        raise InvalidDatabaseError(
            f"map key at offset {self._abs(key_start)} is not a string",
            self._abs(key_start),
            code="non_string_map_key",
        )
