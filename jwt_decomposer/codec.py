"""Strict, offset-aware Base64URL decoding for compact JWT segments."""

from __future__ import annotations

import base64
import binascii
import re

from .errors import JWTDecompositionError

_INVALID_CHARACTER = re.compile(rb"[^A-Za-z0-9_\-=]")
_URL_TO_STANDARD = bytes.maketrans(b"-_", b"+/")


def decode_base64url_segment(
    segment: bytes,
    *,
    segment_name: str,
    segment_start: int,
) -> bytes:
    """Decode one Base64URL segment.

    Canonical unpadded JWT encoding is accepted.  Valid RFC 4648 padding is
    also accepted because URL-safe encoders frequently emit it.  Malformed
    padding or characters raise an error with an absolute input offset.
    """
    if not segment:
        return b""

    invalid = _INVALID_CHARACTER.search(segment)
    if invalid is not None:
        position = invalid.start()
        raise JWTDecompositionError(
            f"{segment_name} contains an invalid Base64URL character "
            f"{segment[position:position + 1]!r} at segment offset {position}",
            code=f"{segment_name}_invalid_base64url_character",
            offset=segment_start + position,
            segment=segment_name,
            segment_offset=position,
            actual=chr(segment[position]),
        )

    padding_position = segment.find(b"=")
    if padding_position >= 0:
        padding = segment[padding_position:]
        data = segment[:padding_position]
        expected_padding = (-len(data)) % 4
        if len(padding) > 2 or padding != b"=" * len(padding):
            position = padding_position + len(padding) - 1
            raise JWTDecompositionError(
                f"{segment_name} has malformed Base64 padding at offset {padding_position}",
                code=f"{segment_name}_invalid_padding",
                offset=segment_start + padding_position,
                segment=segment_name,
                segment_offset=padding_position,
                expected=f"{expected_padding} trailing '=' characters",
                actual=padding.decode("ascii", errors="replace"),
            )
        if len(segment) % 4 != 0 or len(padding) != expected_padding:
            raise JWTDecompositionError(
                f"{segment_name} has incorrect Base64 padding length at offset {padding_position}",
                code=f"{segment_name}_invalid_padding_length",
                offset=segment_start + padding_position,
                segment=segment_name,
                segment_offset=padding_position,
                expected=expected_padding,
                actual=len(padding),
            )
        normalized = segment.translate(_URL_TO_STANDARD)
    else:
        if len(segment) % 4 == 1:
            position = len(segment) - 1
            raise JWTDecompositionError(
                f"{segment_name} length {len(segment)} is not a valid Base64URL group length",
                code=f"{segment_name}_invalid_base64_length",
                offset=segment_start + position,
                segment=segment_name,
                segment_offset=position,
                expected="length mod 4 in {0, 2, 3}",
                actual=len(segment) % 4,
            )
        padding_count = (-len(segment)) % 4
        normalized = segment.translate(_URL_TO_STANDARD) + (b"=" * padding_count)

    try:
        return base64.b64decode(normalized, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise JWTDecompositionError(
            f"{segment_name} could not be Base64URL decoded: {exc}",
            code=f"{segment_name}_base64_decode_failed",
            offset=segment_start,
            segment=segment_name,
            segment_offset=0,
        ) from exc
