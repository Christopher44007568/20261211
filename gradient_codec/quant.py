"""Outlier-aware block quantization.

Each block uses a float32 scale derived from its normal coordinates and a
signed int16 code.  Coordinates extreme relative to the block's 75th
percentile are stored as exact float64 outlier entries.  The format is
self-describing and deterministic.
"""

from __future__ import annotations

import math
import struct
from array import array
from collections.abc import Sequence

from .errors import BlockCodecError

BLOCK_SIZE = 32
CODE_MAX = 32767
OUTLIER_FACTOR = 32.0
MAX_OUTLIERS_PER_BLOCK = 8

FLAG_HAS_OUTLIERS = 0x01

BLOCK_HEADER_STRUCT = struct.Struct("<BfB")
OUTLIER_ENTRY_STRUCT = struct.Struct("<Bd")


def to_float32(value: float) -> float:
    """Round a Python float to the exact float32 value used by the decoder."""
    return struct.unpack("<f", struct.pack("<f", value))[0]


def _round_half_away(value: float) -> int:
    """Round to nearest integer, with halves away from zero."""
    return int(math.floor(abs(value) + 0.5)) * (1 if value >= 0 else -1)


def encode_vector_python(
    values: Sequence[float],
    block_size: int = BLOCK_SIZE,
    outlier_factor: float = OUTLIER_FACTOR,
    max_outliers_per_block: int = MAX_OUTLIERS_PER_BLOCK,
) -> bytes:
    """Encode a finite numeric vector into the compact block format."""
    if block_size <= 0:
        raise BlockCodecError("block_size must be positive")
    if outlier_factor <= 0:
        raise BlockCodecError("outlier_factor must be positive")

    n = len(values)
    output = bytearray()

    for start in range(0, n, block_size):
        block_len = min(block_size, n - start)
        absolute = [abs(float(values[start + j])) for j in range(block_len)]
        ordered_absolute = sorted(absolute)
        q75_index = min(block_len - 1, int(0.75 * (block_len - 1)))
        robust_scale = ordered_absolute[q75_index]

        candidate_outliers = [
            j
            for j, magnitude in enumerate(absolute)
            if magnitude > outlier_factor * robust_scale
        ]
        if len(candidate_outliers) > max_outliers_per_block:
            ranked = sorted(
                range(block_len),
                key=lambda j: (-absolute[j], j),
            )
            outlier_indices = sorted(ranked[:max_outliers_per_block])
        else:
            outlier_indices = candidate_outliers
        outlier_set = set(outlier_indices)

        normal_max = 0.0
        for j in range(block_len):
            if j not in outlier_set:
                normal_max = max(normal_max, absolute[j])

        scale = to_float32(normal_max / CODE_MAX) if normal_max > 0.0 else 0.0
        flags = FLAG_HAS_OUTLIERS if outlier_indices else 0
        output.extend(
            BLOCK_HEADER_STRUCT.pack(flags, scale, len(outlier_indices))
        )

        for local_index in outlier_indices:
            output.extend(
                OUTLIER_ENTRY_STRUCT.pack(
                    local_index,
                    float(values[start + local_index]),
                )
            )

        codes: list[int] = []
        for local_index in range(block_len):
            if local_index in outlier_set:
                continue
            value = float(values[start + local_index])
            if scale == 0.0:
                code = 0
            else:
                code = _round_half_away(value / scale)
                if code > CODE_MAX:
                    code = CODE_MAX
                elif code < -CODE_MAX:
                    code = -CODE_MAX
            codes.append(code)

        if codes:
            output.extend(struct.pack(f"<{len(codes)}h", *codes))

    return bytes(output)


def decode_vector_python(
    payload: bytes,
    length: int,
    block_size: int = BLOCK_SIZE,
) -> array[float]:
    """Decode a block payload back to a float64 array in original order."""
    if length < 0:
        raise BlockCodecError("length must be non-negative")
    result = array("d", [0.0]) * length
    offset = 0

    for start in range(0, length, block_size):
        block_len = min(block_size, length - start)
        if offset + BLOCK_HEADER_STRUCT.size > len(payload):
            raise BlockCodecError("truncated block header")
        flags, scale, outlier_count = BLOCK_HEADER_STRUCT.unpack_from(payload, offset)
        offset += BLOCK_HEADER_STRUCT.size

        outlier_indices: set[int] = set()
        for _ in range(outlier_count):
            if offset + OUTLIER_ENTRY_STRUCT.size > len(payload):
                raise BlockCodecError("truncated outlier entry")
            local_index, value = OUTLIER_ENTRY_STRUCT.unpack_from(payload, offset)
            offset += OUTLIER_ENTRY_STRUCT.size
            if not 0 <= local_index < block_len:
                raise BlockCodecError("outlier index outside block")
            result[start + local_index] = value
            outlier_indices.add(local_index)

        code_count = block_len - len(outlier_indices)
        code_bytes = code_count * 2
        if offset + code_bytes > len(payload):
            raise BlockCodecError("truncated quantized code section")
        codes = struct.unpack_from(f"<{code_count}h", payload, offset)
        offset += code_bytes

        code_position = 0
        for local_index in range(block_len):
            if local_index in outlier_indices:
                continue
            code = codes[code_position]
            code_position += 1
            result[start + local_index] = code * scale

        if flags & ~FLAG_HAS_OUTLIERS:
            raise BlockCodecError(f"unknown block flags: {flags:#x}")

    if offset != len(payload):
        raise BlockCodecError(
            f"{len(payload) - offset} trailing bytes after decoding {length} values"
        )
    return result


def raw_float64_bytes(values: Sequence[float]) -> bytes:
    """Serialize a lossless float64 vector using the platform's native order."""
    return array("d", values).tobytes()


def raw_float64_decode(payload: bytes, length: int) -> array[float]:
    """Decode a lossless float64 payload."""
    expected = length * 8
    if len(payload) != expected:
        raise BlockCodecError(f"raw float64 payload length {len(payload)} != {expected}")
    result = array("d")
    result.frombytes(payload)
    return result


try:  # pragma: no cover - the C kernel is an optional acceleration path
    from .native import NATIVE_AVAILABLE, native_decode, native_encode
except Exception:  # pragma: no cover - keep the package usable without a compiler
    NATIVE_AVAILABLE = False
    native_encode = None  # type: ignore[assignment]
    native_decode = None  # type: ignore[assignment]


def encode_vector(
    values: Sequence[float],
    block_size: int = BLOCK_SIZE,
    outlier_factor: float = OUTLIER_FACTOR,
    max_outliers_per_block: int = MAX_OUTLIERS_PER_BLOCK,
) -> bytes:
    """Encode using the C kernel for the canonical format, Python otherwise."""
    if (
        NATIVE_AVAILABLE
        and native_encode is not None
        and block_size == BLOCK_SIZE
        and outlier_factor == OUTLIER_FACTOR
        and max_outliers_per_block == MAX_OUTLIERS_PER_BLOCK
    ):
        try:
            return native_encode(values)
        except Exception:
            pass
    return encode_vector_python(
        values,
        block_size=block_size,
        outlier_factor=outlier_factor,
        max_outliers_per_block=max_outliers_per_block,
    )


def decode_vector(
    payload: bytes,
    length: int,
    block_size: int = BLOCK_SIZE,
) -> array[float]:
    """Decode using the C kernel for the canonical format, Python otherwise."""
    if NATIVE_AVAILABLE and native_decode is not None and block_size == BLOCK_SIZE:
        try:
            return native_decode(payload, length)
        except Exception:
            pass
    return decode_vector_python(payload, length, block_size=block_size)
