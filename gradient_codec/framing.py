"""Deterministic binary framing with CRC-32 validation."""

from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass

from .errors import FrameError

MAGIC = b"GRC1"
VERSION = 1

KIND_RAW = 1
KIND_QUANTIZED = 2
KIND_CORRECTION = 3

# magic(4) version(1) kind(1) worker(2) step(4) seq(4) length(4)
HEADER_STRUCT = struct.Struct("<4sBBHIII")
HEADER_SIZE = HEADER_STRUCT.size
CRC_STRUCT = struct.Struct("<I")
CRC_SIZE = CRC_STRUCT.size


@dataclass(frozen=True)
class Frame:
    worker_id: int
    step: int
    seq: int
    kind: int
    payload: bytes


def encode_frame(
    worker_id: int,
    step: int,
    kind: int,
    payload: bytes,
    seq: int | None = None,
) -> bytes:
    """Serialize one frame and append a CRC over header and payload."""
    if not 0 <= worker_id <= 0xFFFF:
        raise FrameError(f"worker id out of uint16 range: {worker_id}")
    if not 0 <= step <= 0xFFFFFFFF:
        raise FrameError(f"step out of uint32 range: {step}")
    if seq is None:
        seq = step
    if not 0 <= seq <= 0xFFFFFFFF:
        raise FrameError(f"sequence out of uint32 range: {seq}")
    if len(payload) > 0xFFFFFFFF:
        raise FrameError("payload too large for uint32 length")

    header = HEADER_STRUCT.pack(
        MAGIC,
        VERSION,
        kind,
        worker_id,
        step,
        seq,
        len(payload),
    )
    crc = zlib.crc32(header + payload) & 0xFFFFFFFF
    return header + payload + CRC_STRUCT.pack(crc)


def decode_frame(data: bytes) -> Frame:
    """Validate and decode a frame."""
    minimum = HEADER_SIZE + CRC_SIZE
    if len(data) < minimum:
        raise FrameError(f"frame is too short: {len(data)} < {minimum}")

    magic, version, kind, worker_id, step, seq, payload_len = HEADER_STRUCT.unpack_from(
        data, 0
    )
    if magic != MAGIC:
        raise FrameError(f"bad magic: {magic!r}")
    if version != VERSION:
        raise FrameError(f"unsupported frame version: {version}")

    expected_length = HEADER_SIZE + payload_len + CRC_SIZE
    if len(data) != expected_length:
        raise FrameError(
            f"frame length mismatch: have {len(data)}, expected {expected_length}"
        )

    payload_start = HEADER_SIZE
    payload_end = HEADER_SIZE + payload_len
    payload = data[payload_start:payload_end]
    stored_crc = CRC_STRUCT.unpack_from(data, payload_end)[0]
    actual_crc = zlib.crc32(data[:payload_end]) & 0xFFFFFFFF
    if stored_crc != actual_crc:
        raise FrameError("CRC-32 mismatch")

    return Frame(
        worker_id=worker_id,
        step=step,
        seq=seq,
        kind=kind,
        payload=payload,
    )
