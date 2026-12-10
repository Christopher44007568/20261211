"""Small MaxMind DB encoder used by the self-contained tests."""

from __future__ import annotations

import struct
from typing import Any

METADATA_MARKER = b"\xab\xcd\xefMaxMind.com"


def control(type_num: int, size: int) -> bytes:
    extended = b""
    if type_num > 7:
        extended = bytes([type_num - 7])
        type_num = 0
    if size < 29:
        return bytes([(type_num << 5) | size]) + extended
    if size < 285:
        return bytes([(type_num << 5) | 29]) + extended + bytes([size - 29])
    if size < 65821:
        return (
            bytes([(type_num << 5) | 30])
            + extended
            + (size - 285).to_bytes(2, "big")
        )
    return (
        bytes([(type_num << 5) | 31])
        + extended
        + (size - 65821).to_bytes(3, "big")
    )


def encode(value: Any) -> bytes:
    if isinstance(value, str):
        raw = value.encode("utf-8")
        return control(2, len(raw)) + raw
    if isinstance(value, (bytes, bytearray)):
        raw = bytes(value)
        return control(4, len(raw)) + raw
    if isinstance(value, bool):
        return control(14, int(value))
    if isinstance(value, float):
        return control(3, 8) + struct.pack(">d", value)
    if isinstance(value, int):
        if value < 0:
            raw = value.to_bytes(4, "big", signed=True)
            return control(8, len(raw)) + raw
        raw = value.to_bytes((value.bit_length() + 7) // 8, "big")
        return control(5, len(raw)) + raw
    if isinstance(value, list):
        return control(11, len(value)) + b"".join(encode(item) for item in value)
    if isinstance(value, dict):
        chunks = [control(7, len(value))]
        for key, item in value.items():
            chunks.append(encode(key))
            chunks.append(encode(item))
        return b"".join(chunks)
    if value is None:
        return control(13, 0)
    raise TypeError(f"cannot encode {value!r}")


def pointer(target: int) -> bytes:
    if target < 2048:
        return bytes([0x20 | ((target >> 8) & 0x07), target & 0xFF])
    if target < 526336:
        value = target - 2048
        return bytes([0x28 | ((value >> 16) & 0x07)]) + value.to_bytes(2, "big")
    if target < 134217728:
        value = target - 526336
        return bytes([0x30 | ((value >> 24) & 0x07)]) + value.to_bytes(3, "big")
    return b"\x38" + target.to_bytes(4, "big")


def node_bytes(left: int, right: int, record_size: int) -> bytes:
    if record_size == 24:
        return left.to_bytes(3, "big") + right.to_bytes(3, "big")
    if record_size == 28:
        left_low = left & 0xFFFFFF
        right_low = right & 0xFFFFFF
        middle = ((left >> 20) & 0xF0) | ((right >> 24) & 0x0F)
        return left_low.to_bytes(3, "big") + bytes([middle]) + right_low.to_bytes(3, "big")
    if record_size == 32:
        return left.to_bytes(4, "big") + right.to_bytes(4, "big")
    raise ValueError("record_size must be 24, 28, or 32")


def build_database(
    records: list[int],
    *,
    ip_version: int,
    record_size: int = 24,
    data: bytes = b"",
    database_type: str = "Test",
    build_epoch: int = 1,
) -> bytes:
    if len(records) % 2:
        raise ValueError("records must contain left/right pairs")
    tree = b"".join(
        node_bytes(records[index], records[index + 1], record_size)
        for index in range(0, len(records), 2)
    )
    metadata = {
        "binary_format_major_version": 2,
        "binary_format_minor_version": 0,
        "build_epoch": build_epoch,
        "database_type": database_type,
        "description": {"en": "test"},
        "ip_version": ip_version,
        "languages": ["en"],
        "node_count": len(records) // 2,
        "record_size": record_size,
    }
    return tree + bytes(16) + data + METADATA_MARKER + encode(metadata)


def one_record_database(
    value: Any,
    *,
    ip_version: int = 4,
    record_size: int = 24,
) -> tuple[bytes, int]:
    data = encode(value)
    node_count = 1
    data_pointer = node_count + 16
    return (
        build_database(
            [data_pointer, node_count],
            ip_version=ip_version,
            record_size=record_size,
            data=data,
        ),
        data_pointer,
    )
