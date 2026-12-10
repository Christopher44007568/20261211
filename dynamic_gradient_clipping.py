"""Stateless dynamic gradient clipping with sharded four-byte transport.

The module is intentionally dependency-free.  A shard is never skipped: empty
shards still carry a header, and zero values remain explicit elements.
"""

from __future__ import annotations

import array
import math
import struct
import sys
from dataclasses import dataclass
from typing import Sequence


WIRE_VERSION = 1
FLAG_BLOCK_FLOAT = 0
FLAG_IEEE_FLOAT32 = 1
HEADER = struct.Struct("<BBHII")
BLOCK_HEADER = struct.Struct("<IBB")
FLOAT64_SIZE = 8
PACKED_SIZE = 4
BLOCK_SCALE_FLOAT32 = 0
BLOCK_SCALE_FLOAT64 = 1


def _finite_float_and_count(values: Sequence[float]) -> int:
    nonzero = 0
    for value in values:
        if not math.isfinite(value):
            raise ValueError("all gradient elements must be finite")
        nonzero += value != 0.0
    return nonzero


def effective_count(values: Sequence[float]) -> int:
    """Count finite nonzero elements."""

    return sum(value != 0.0 for value in values)


def _float32_probe(values: Sequence[float]) -> tuple[array.array, list[int]]:
    try:
        packed = array.array("f", values)
    except OverflowError:
        return array.array("f"), list(range(len(values)))

    positions = [
        index
        for index, (original, converted) in enumerate(zip(values, packed))
        if not math.isfinite(converted)
        or (original != 0.0 and converted == 0.0)
    ]
    return packed, positions


def _encode_single_block(values: Sequence[float]) -> bytes:
    nonzero = [value for value in values if value != 0.0]
    scale = max((abs(value) for value in nonzero), default=0.0)
    if scale == 0.0:
        coefficients = [0.0 for _ in values]
    else:
        coefficients = [value / scale for value in values]

    try:
        packed_scale = struct.unpack("<f", struct.pack("<f", scale))[0]
    except OverflowError:
        packed_scale = 0.0

    if scale != 0.0 and (
        not math.isfinite(packed_scale) or packed_scale == 0.0
    ):
        scale_payload = struct.pack("<d", scale)
        scale_type = BLOCK_SCALE_FLOAT64
    else:
        scale_payload = struct.pack("<f", scale)
        scale_type = BLOCK_SCALE_FLOAT32

    return (
        BLOCK_HEADER.pack(len(values), scale_type, 0)
        + scale_payload
        + _float32_bytes(coefficients)
    )


def _encode_direct_block(
    values: Sequence[float], packed_values: array.array
) -> bytes:
    if sys.byteorder != "little":
        packed_values = array.array("f", packed_values)
        packed_values.byteswap()
    return (
        BLOCK_HEADER.pack(len(values), BLOCK_SCALE_FLOAT32, 0)
        + struct.pack("<f", 1.0)
        + packed_values.tobytes()
    )


def _block_bytes(
    values: Sequence[float],
    packed_values: array.array,
    extreme_positions: Sequence[int],
) -> bytes:
    if not values:
        return b""

    chunks = []
    start = 0
    for position in extreme_positions:
        if position > start:
            block_values = values[start:position]
            block_packed = packed_values[start:position]
            chunks.append((block_values, block_packed))
        chunks.append((values[position : position + 1], None))
        start = position + 1
    if start < len(values):
        block_values = values[start:]
        chunks.append((block_values, packed_values[start:]))

    return b"".join(
        _encode_direct_block(chunk, packed_chunk)
        if packed_chunk is not None
        else _encode_single_block(chunk)
        for chunk, packed_chunk in chunks
    )


def _decode_blocks(payload: bytes, count: int) -> list[float]:
    values: list[float] = []
    offset = 0
    while offset < len(payload):
        if len(payload) - offset < BLOCK_HEADER.size + PACKED_SIZE:
            raise ValueError("truncated block header")
        block_count, scale_type, reserved = BLOCK_HEADER.unpack(
            payload[offset : offset + BLOCK_HEADER.size]
        )
        offset += BLOCK_HEADER.size
        if reserved != 0:
            raise ValueError("reserved block bits must be zero")
        if block_count == 0:
            raise ValueError("empty gradient block is invalid")
        if scale_type == BLOCK_SCALE_FLOAT32:
            scale = struct.unpack("<f", payload[offset : offset + 4])[0]
            offset += 4
        elif scale_type == BLOCK_SCALE_FLOAT64:
            scale = struct.unpack("<d", payload[offset : offset + 8])[0]
            offset += 8
        else:
            raise ValueError(f"unknown block scale type: {scale_type}")

        coefficient_size = block_count * PACKED_SIZE
        if len(payload) - offset < coefficient_size:
            raise ValueError("truncated block coefficients")
        coefficients = array.array("f")
        coefficients.frombytes(payload[offset : offset + coefficient_size])
        if sys.byteorder != "little":
            coefficients.byteswap()
        offset += coefficient_size
        values.extend(value * scale for value in coefficients)

    if len(values) != count:
        raise ValueError("block payload size does not match element count")
    return values


def _float32_bytes(values: Sequence[float]) -> bytes:
    packed = array.array("f", values)
    if sys.byteorder != "little":
        packed.byteswap()
    return packed.tobytes()


def _float64_bytes(values: Sequence[float]) -> bytes:
    packed = array.array("d", values)
    if sys.byteorder != "little":
        packed.byteswap()
    return packed.tobytes()


def pack_float64_shard(values: Sequence[float]) -> bytes:
    """Build the uncompressed reference message for one shard."""

    _finite_float_and_count(values)
    header = HEADER.pack(
        WIRE_VERSION,
        FLAG_IEEE_FLOAT32,
        0,
        len(values),
        effective_count(values),
    )
    return header + _float64_bytes(values)


def encode_shard(values: Sequence[float]) -> bytes:
    """Encode a shard without removing zeros, outliers, or empty elements."""

    count = len(values)
    nonzero = _finite_float_and_count(values)

    packed_values, extreme_positions = _float32_probe(values)
    if not extreme_positions:
        flag = FLAG_IEEE_FLOAT32
        if sys.byteorder != "little":
            packed_values = array.array("f", packed_values)
            packed_values.byteswap()
        payload = packed_values.tobytes()
    else:
        flag = FLAG_BLOCK_FLOAT
        payload = _block_bytes(values, packed_values, extreme_positions)

    return HEADER.pack(WIRE_VERSION, flag, 0, count, nonzero) + payload


def decode_shard(message: bytes) -> list[float]:
    """Decode a message and verify its element and effective-count metadata."""

    if len(message) < HEADER.size:
        raise ValueError("shard message is shorter than its header")

    version, flag, reserved, count, nonzero = HEADER.unpack(message[: HEADER.size])
    if version != WIRE_VERSION:
        raise ValueError(f"unsupported wire version: {version}")
    if reserved != 0:
        raise ValueError("reserved header bits must be zero")

    payload = message[HEADER.size :]
    if flag == FLAG_IEEE_FLOAT32:
        if len(payload) != count * PACKED_SIZE:
            raise ValueError("shard payload size does not match element count")
        packed = array.array("f")
        packed.frombytes(payload)
        if sys.byteorder != "little":
            packed.byteswap()
        values = packed.tolist()
    elif flag == FLAG_BLOCK_FLOAT:
        values = _decode_blocks(payload, count)
    else:
        raise ValueError(f"unknown wire flag: {flag}")

    decoded_nonzero = len(values) - values.count(0.0)
    if any(not math.isfinite(value) for value in values):
        raise ValueError("decoded shard contains a non-finite element")
    if decoded_nonzero != nonzero:
        raise ValueError("effective element count changed during transport")

    return values


def decode_float64_shard(message: bytes) -> list[float]:
    """Decode the uncompressed reference message produced for benchmarking."""

    if len(message) < HEADER.size:
        raise ValueError("shard message is shorter than its header")

    version, flag, reserved, count, nonzero = HEADER.unpack(message[: HEADER.size])
    if version != WIRE_VERSION:
        raise ValueError(f"unsupported wire version: {version}")
    if flag != FLAG_IEEE_FLOAT32:
        raise ValueError("float64 reference message used the wrong flag")
    if reserved != 0:
        raise ValueError("reserved header bits must be zero")

    payload = message[HEADER.size :]
    if len(payload) != count * FLOAT64_SIZE:
        raise ValueError("float64 payload size does not match element count")

    packed = array.array("d")
    packed.frombytes(payload)
    if sys.byteorder != "little":
        packed.byteswap()
    values = packed.tolist()
    decoded_nonzero = len(values) - values.count(0.0)
    if any(not math.isfinite(value) for value in values):
        raise ValueError("decoded shard contains a non-finite element")
    if decoded_nonzero != nonzero:
        raise ValueError("effective element count changed during transport")
    return values


def _median_sorted(values: Sequence[float]) -> float:
    middle = len(values) // 2
    if len(values) % 2:
        return values[middle]
    return (values[middle - 1] + values[middle]) / 2.0


class DynamicGradientClipper:
    """Element-wise clipping based only on the current gradient step."""

    def __init__(self, outlier_factor: float = 3.0) -> None:
        if outlier_factor <= 0.0:
            raise ValueError("outlier_factor must be positive")
        self.outlier_factor = outlier_factor

    def threshold(self, gradient: Sequence[float]) -> float:
        magnitudes = sorted(abs(value) for value in gradient if value != 0.0)
        if not magnitudes:
            return 0.0

        median = _median_sorted(magnitudes)
        deviations = sorted(abs(value - median) for value in magnitudes)
        mad = _median_sorted(deviations)

        # The relative fallback handles discrete samples whose MAD is exactly
        # zero. No threshold, scale, or statistic is retained between steps.
        robust_sigma = 1.4826 * mad if mad > 0.0 else median
        return median + self.outlier_factor * robust_sigma

    def clip(self, gradient: Sequence[float]) -> list[float]:
        threshold = self.threshold(gradient)
        if threshold == 0.0:
            return [0.0 for _ in gradient]

        clipped = []
        for value in gradient:
            magnitude = abs(value)
            if magnitude > threshold:
                value = math.copysign(threshold, value)
            clipped.append(value)
        return clipped


def reference_step(
    params: Sequence[float],
    gradient: Sequence[float],
    learning_rate: float,
    clipper: DynamicGradientClipper,
) -> list[float]:
    """Single-machine reference trajectory using the original float64 values."""

    if len(params) != len(gradient):
        raise ValueError("params and gradient must have the same length")
    clipped = clipper.clip(gradient)
    return [param - learning_rate * grad for param, grad in zip(params, clipped)]


@dataclass(frozen=True)
class ShardedStepResult:
    params: list[float]
    decoded_gradient: list[float]
    threshold: float
    messages: list[bytes]
    effective_count: int
    communication_bytes: int
    reference_communication_bytes: int
    trajectory_ok: bool
    max_relative_deviation: float
    max_absolute_deviation: float
    clipped_branch_matches: bool

    @property
    def communication_saving(self) -> float:
        if not self.trajectory_ok or self.reference_communication_bytes == 0:
            return 0.0
        return (
            self.reference_communication_bytes - self.communication_bytes
        ) / self.reference_communication_bytes


def max_relative_deviation(expected: Sequence[float], actual: Sequence[float]) -> float:
    worst = 0.0
    for left, right in zip(expected, actual):
        scale = max(abs(left), abs(right), 1e-300)
        worst = max(worst, abs(left - right) / scale)
    return worst


def max_absolute_deviation(expected: Sequence[float], actual: Sequence[float]) -> float:
    return max((abs(left - right) for left, right in zip(expected, actual)), default=0.0)


def clipped_branch_matches(
    expected_gradient: Sequence[float],
    decoded_gradient: Sequence[float],
    threshold: float,
) -> bool:
    return all(
        (abs(left) > threshold) == (abs(right) > threshold)
        for left, right in zip(expected_gradient, decoded_gradient)
    )


def relative_parameter_deviation(
    expected: Sequence[float], actual: Sequence[float]
) -> float:
    """Relative step error normalized by the parameter vector magnitude."""

    scale = max((abs(value) for value in expected), default=0.0)
    if scale == 0.0:
        return 0.0
    return max_absolute_deviation(expected, actual) / scale


def sharded_step(
    params: Sequence[float],
    shards: Sequence[Sequence[float]],
    learning_rate: float,
    clipper: DynamicGradientClipper,
    deviation_limit: float = 1e-6,
) -> ShardedStepResult:
    """Run the sharded path and gate savings on trajectory agreement."""

    messages = [encode_shard(shard) for shard in shards]
    decoded_shards = [decode_shard(message) for message in messages]

    decoded_gradient: list[float] = []
    transported_count = 0
    for original, decoded in zip(shards, decoded_shards):
        if len(original) != len(decoded):
            raise ValueError("element count changed during transport")
        transported_count += effective_count(decoded)
        decoded_gradient.extend(decoded)

    if len(params) != len(decoded_gradient):
        raise ValueError("sharded gradient length does not match parameter length")

    original_count = sum(effective_count(shard) for shard in shards)
    if original_count != transported_count:
        raise ValueError("effective element counts are inconsistent")

    full_gradient = [value for shard in shards for value in shard]
    expected_clipped = clipper.clip(full_gradient)
    expected_params = [
        param - learning_rate * grad
        for param, grad in zip(params, expected_clipped)
    ]
    actual_params = reference_step(
        params, decoded_gradient, learning_rate, clipper
    )
    deviation = relative_parameter_deviation(expected_params, actual_params)
    reference_threshold = clipper.threshold(full_gradient)
    branch_matches = clipped_branch_matches(
        full_gradient, decoded_gradient, reference_threshold
    )
    trajectory_ok = deviation <= deviation_limit and branch_matches

    reference_bytes = sum(
        len(pack_float64_shard(shard)) for shard in shards
    )
    actual_bytes = sum(len(message) for message in messages)

    return ShardedStepResult(
        params=actual_params,
        decoded_gradient=decoded_gradient,
        threshold=clipper.threshold(decoded_gradient),
        messages=messages,
        effective_count=transported_count,
        communication_bytes=actual_bytes,
        reference_communication_bytes=reference_bytes,
        trajectory_ok=trajectory_ok,
        max_relative_deviation=deviation,
        max_absolute_deviation=max_absolute_deviation(
            expected_params, actual_params
        ),
        clipped_branch_matches=branch_matches,
    )
