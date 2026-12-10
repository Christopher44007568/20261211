"""Versioned, lossless codec for float32 intermediate tensors.

The default sparse profile preserves every IEEE-754 bit pattern.  It removes
exact positive-zero words through a bit mask and compresses the remaining
little-endian float32 words with zlib.  The explicit header makes the wire
format independent of the host's native byte order and allows the receiver to
validate section lengths.
"""

from __future__ import annotations

import hashlib
import struct
import zlib
from dataclasses import dataclass
from typing import Union

import numpy as np

from .compression import ZSTD


MAGIC = b"ITR1"
FORMAT_VERSION = 1
DTYPE_FLOAT32 = 0
FORMAT_SPARSE_ZLIB = 1
FORMAT_RAW_ZLIB = 2
FORMAT_RAW_NONE = 3
FORMAT_SPARSE_ZSTD = 4

FIXED_HEADER = struct.Struct("<4s5BQ")
LENGTHS = struct.Struct("<5Q")


@dataclass(frozen=True)
class CodecPayload:
    """An encoded tensor plus the accounting information used by the link."""

    data: bytes
    shape: tuple[int, ...]
    raw_bytes: int
    format_code: int
    encoded_bytes: int
    raw_digest: str
    payload_digest: str

    @property
    def format_name(self) -> str:
        return {
            FORMAT_SPARSE_ZLIB: "lossless-sparse-zlib",
            FORMAT_RAW_ZLIB: "lossless-raw-zlib",
            FORMAT_RAW_NONE: "raw-float32",
            FORMAT_SPARSE_ZSTD: "lossless-sparse-zstd",
        }[self.format_code]

    @property
    def payload_ratio(self) -> float:
        if self.raw_bytes == 0:
            return 0.0
        return self.encoded_bytes / self.raw_bytes

    @property
    def payload_reduction(self) -> float:
        if self.raw_bytes == 0:
            return 0.0
        return 1.0 - self.payload_ratio


PayloadLike = Union[CodecPayload, bytes, bytearray, memoryview]


def _pack_header(
    shape: tuple[int, ...],
    format_code: int,
    lengths: tuple[int, int, int, int, int],
    numel: int,
) -> bytes:
    parts = [
        FIXED_HEADER.pack(
            MAGIC,
            FORMAT_VERSION,
            format_code,
            DTYPE_FLOAT32,
            len(shape),
            0,
            numel,
        )
    ]
    parts.extend(struct.pack("<I", int(dimension)) for dimension in shape)
    parts.append(LENGTHS.pack(*(int(value) for value in lengths)))
    return b"".join(parts)


def _encode_sparse(
    array: np.ndarray,
    *,
    format_code: int,
    compress_section,
) -> bytes:
    flat = array.reshape(-1)
    words = flat.view(np.uint32)

    # IEEE positive zero has word zero.  Negative zero has word 0x80000000 and
    # remains in the value section so signed-zero bits are preserved.
    mask = words != np.uint32(0)
    mask_packed = np.packbits(mask)
    mask_raw = mask_packed.tobytes()

    nonzero_values = flat[mask]
    value_raw = np.ascontiguousarray(nonzero_values, dtype=np.float32).tobytes()

    mask_compressed = compress_section(mask_raw) if mask_raw else b""
    value_compressed = compress_section(value_raw) if value_raw else b""

    lengths = (
        len(mask_raw),
        len(mask_compressed),
        int(mask.sum()),
        len(value_raw),
        len(value_compressed),
    )
    header = _pack_header(array.shape, format_code, lengths, array.size)
    return header + mask_compressed + value_compressed


def _encode_sparse_zlib(array: np.ndarray, level: int) -> bytes:
    return _encode_sparse(
        array,
        format_code=FORMAT_SPARSE_ZLIB,
        compress_section=lambda data: zlib.compress(data, level),
    )


def _encode_sparse_zstd(array: np.ndarray, level: int) -> bytes:
    if not ZSTD.available:
        raise RuntimeError("sparse-zstd profile requires libzstd.so.1")
    return _encode_sparse(
        array,
        format_code=FORMAT_SPARSE_ZSTD,
        compress_section=lambda data: ZSTD.compress(data, level),
    )


def _encode_raw_zlib(array: np.ndarray, level: int) -> bytes:
    raw = array.tobytes()
    compressed = zlib.compress(raw, level)
    lengths = (len(raw), len(compressed), 0, 0, 0)
    header = _pack_header(array.shape, FORMAT_RAW_ZLIB, lengths, array.size)
    return header + compressed


def _encode_raw_none(array: np.ndarray) -> bytes:
    raw = array.tobytes()
    lengths = (len(raw), len(raw), 0, 0, 0)
    header = _pack_header(array.shape, FORMAT_RAW_NONE, lengths, array.size)
    return header + raw


def encode_float32(
    tensor: np.ndarray,
    profile: str = "auto",
    compression_level: int = 6,
) -> CodecPayload:
    """Encode a contiguous float32 tensor.

    ``profile="auto"`` evaluates the sparse, compressed-raw, and uncompressed
    representations and returns the smallest one.  The named profiles allow a
    benchmark to measure one deterministic wire format.
    """

    array = np.asarray(tensor, dtype=np.float32)
    if not array.flags.c_contiguous:
        array = np.ascontiguousarray(array)

    shape = tuple(int(dimension) for dimension in array.shape)
    raw_bytes = int(array.nbytes)
    raw_digest = hashlib.sha256(array.tobytes()).hexdigest()

    if profile == "sparse-zlib":
        candidates = [_encode_sparse_zlib(array, compression_level)]
    elif profile == "sparse-zstd":
        candidates = [_encode_sparse_zstd(array, compression_level)]
    elif profile == "raw-zlib":
        candidates = [_encode_raw_zlib(array, compression_level)]
    elif profile == "raw":
        candidates = [_encode_raw_none(array)]
    elif profile == "auto":
        candidates = [
            _encode_sparse_zstd(array, compression_level)
            if ZSTD.available
            else _encode_sparse_zlib(array, compression_level),
            _encode_sparse_zlib(array, compression_level),
            _encode_raw_zlib(array, compression_level),
            _encode_raw_none(array),
        ]
    else:
        raise ValueError(f"unknown codec profile: {profile!r}")

    data = min(candidates, key=len)
    fixed = FIXED_HEADER.unpack_from(data, 0)
    format_code = int(fixed[2])
    payload_digest = hashlib.sha256(data).hexdigest()

    return CodecPayload(
        data=data,
        shape=shape,
        raw_bytes=raw_bytes,
        format_code=format_code,
        encoded_bytes=len(data),
        raw_digest=raw_digest,
        payload_digest=payload_digest,
    )


def decode_float32(payload: PayloadLike) -> np.ndarray:
    """Decode a payload produced by :func:`encode_float32`."""

    if isinstance(payload, CodecPayload):
        data = payload.data
    elif isinstance(payload, (bytearray, memoryview)):
        data = bytes(payload)
    else:
        data = bytes(payload)

    if len(data) < FIXED_HEADER.size:
        raise ValueError("payload is shorter than the codec header")

    magic, version, format_code, dtype_code, ndim, _reserved, numel = (
        FIXED_HEADER.unpack_from(data, 0)
    )
    if magic != MAGIC:
        raise ValueError("invalid tensor codec magic")
    if version != FORMAT_VERSION:
        raise ValueError(f"unsupported codec version: {version}")
    if dtype_code != DTYPE_FLOAT32:
        raise ValueError(f"unsupported dtype code: {dtype_code}")
    if ndim < 0 or ndim > 16:
        raise ValueError(f"invalid tensor rank: {ndim}")

    offset = FIXED_HEADER.size
    shape = tuple(
        struct.unpack_from("<I", data, offset + 4 * index)[0]
        for index in range(ndim)
    )
    offset += 4 * ndim

    if len(data) < offset + LENGTHS.size:
        raise ValueError("payload is truncated in the length block")
    lengths = LENGTHS.unpack_from(data, offset)
    offset += LENGTHS.size

    if int(np.prod(shape, dtype=np.int64)) != numel:
        raise ValueError("shape product does not match header element count")

    if format_code in (FORMAT_SPARSE_ZLIB, FORMAT_SPARSE_ZSTD):
        (
            mask_raw_len,
            mask_compressed_len,
            value_count,
            value_raw_len,
            value_compressed_len,
        ) = lengths

        mask_end = offset + mask_compressed_len
        if mask_end > len(data):
            raise ValueError("compressed mask section is truncated")
        mask_compressed = data[offset:mask_end]
        offset = mask_end

        value_end = offset + value_compressed_len
        if value_end > len(data):
            raise ValueError("compressed value section is truncated")
        value_compressed = data[offset:value_end]

        if format_code == FORMAT_SPARSE_ZLIB:
            mask_raw = (
                zlib.decompress(mask_compressed) if mask_compressed else b""
            )
            value_raw = (
                zlib.decompress(value_compressed) if value_compressed else b""
            )
        else:
            mask_raw = (
                ZSTD.decompress(mask_compressed, mask_raw_len)
                if mask_compressed
                else b""
            )
            value_raw = (
                ZSTD.decompress(value_compressed, value_raw_len)
                if value_compressed
                else b""
            )
        if len(mask_raw) != mask_raw_len:
            raise ValueError("decoded mask length does not match header")

        mask_bits = np.frombuffer(mask_raw, dtype=np.uint8)
        mask = np.unpackbits(mask_bits)[:numel].astype(bool)

        if len(value_raw) != value_raw_len:
            raise ValueError("decoded value length does not match header")

        values = np.frombuffer(value_raw, dtype="<f4").astype(np.float32)
        if values.size != value_count:
            raise ValueError("nonzero value count does not match mask")

        result = np.zeros(numel, dtype=np.float32)
        if value_count:
            result[mask] = values
        return result.reshape(shape).copy()

    if format_code in (FORMAT_RAW_ZLIB, FORMAT_RAW_NONE):
        raw_len, section_len = lengths[0], lengths[1]
        section_end = offset + section_len
        if section_end > len(data):
            raise ValueError("raw tensor section is truncated")
        section = data[offset:section_end]

        if format_code == FORMAT_RAW_ZLIB:
            raw = zlib.decompress(section)
        else:
            raw = section

        if len(raw) != raw_len:
            raise ValueError("raw tensor length does not match header")

        result = np.frombuffer(raw, dtype="<f4").astype(np.float32)
        return result.reshape(shape).copy()

    raise ValueError(f"unsupported codec format: {format_code}")
