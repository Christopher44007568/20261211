"""JSON parsing that preserves duplicate object member identities."""

from __future__ import annotations

import json
from typing import Any

from .errors import JWTDecompositionError


class JsonObject(dict):
    """A JSON object with its original ordered member pairs retained.

    Ordinary mapping access uses the last value for a repeated key, matching
    Python's standard ``json`` behavior.  ``pairs`` and :meth:`get_all` keep
    every declaration so duplicate claims cannot disappear.
    """

    __slots__ = ("pairs", "duplicate_keys")

    def __init__(self, pairs: list[tuple[str, Any]]) -> None:
        super().__init__(pairs)
        self.pairs: tuple[tuple[str, Any], ...] = tuple(pairs)
        seen: set[str] = set()
        duplicate_keys: list[str] = []
        for key, _value in self.pairs:
            if key in seen and key not in duplicate_keys:
                duplicate_keys.append(key)
            seen.add(key)
        self.duplicate_keys: tuple[str, ...] = tuple(duplicate_keys)

    def get_all(self, key: str) -> list[Any]:
        """Return every value declared for ``key`` in source order."""
        return [value for member_key, value in self.pairs if member_key == key]

    def as_plain(self) -> dict[str, Any]:
        """Return a normal dictionary with nested duplicate-aware objects converted."""
        return _to_plain(self)


def _to_plain(value: Any) -> Any:
    if isinstance(value, JsonObject):
        return {key: _to_plain(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_to_plain(item) for item in value]
    if isinstance(value, tuple):
        return [_to_plain(item) for item in value]
    return value


def parse_json_segment(
    decoded: bytes,
    *,
    segment_name: str,
    segment_start: int,
    encoded_segment: bytes,
) -> JsonObject:
    """Parse a decoded header or payload segment into a :class:`JsonObject`."""
    try:
        text = decoded.decode("utf-8")
    except UnicodeDecodeError as exc:
        mapped = map_decoded_byte_to_encoded(encoded_segment, decoded, exc.start)
        raise JWTDecompositionError(
            f"{segment_name} is not valid UTF-8 at decoded byte {exc.start}",
            code=f"{segment_name}_invalid_utf8",
            offset=segment_start + mapped,
            segment=segment_name,
            segment_offset=mapped,
            decoded_offset=exc.start,
        ) from exc

    decoder = json.JSONDecoder(object_pairs_hook=JsonObject)
    try:
        value = decoder.decode(text)
    except json.JSONDecodeError as exc:
        decoded_byte = len(text[: exc.pos].encode("utf-8", errors="replace"))
        mapped = map_decoded_byte_to_encoded(encoded_segment, decoded, decoded_byte)
        raise JWTDecompositionError(
            f"Invalid JSON in {segment_name} at JSON character {exc.pos}: {exc.msg}",
            code=f"{segment_name}_invalid_json",
            offset=segment_start + mapped,
            segment=segment_name,
            segment_offset=mapped,
            decoded_offset=exc.pos,
        ) from exc

    if not isinstance(value, JsonObject):
        actual_type = type(value).__name__
        raise JWTDecompositionError(
            f"{segment_name} must be a JSON object, got {actual_type}",
            code=f"{segment_name}_not_object",
            offset=segment_start,
            segment=segment_name,
            segment_offset=0,
            expected="JSON object",
            actual=actual_type,
        )
    return value


def map_decoded_byte_to_encoded(
    encoded_segment: bytes, decoded_segment: bytes, decoded_byte_offset: int
) -> int:
    """Map a decoded byte position to a conservative encoded-segment offset.

    Base64 groups are independent.  The mapping is used only for error
    coordinates; structural dot and padding errors have exact lexical
    offsets before decoding.
    """
    if decoded_byte_offset <= 0:
        return 0
    if decoded_byte_offset >= len(decoded_segment):
        return len(encoded_segment)

    decoded_seen = 0
    for group_start in range(0, len(encoded_segment), 4):
        group = encoded_segment[group_start : group_start + 4]
        padding_at = group.find(b"=")
        data_chars = group if padding_at < 0 else group[:padding_at]
        decoded_count = {2: 1, 3: 2, 4: 3}.get(len(data_chars), 0)
        for within_group in range(decoded_count):
            if decoded_seen + within_group == decoded_byte_offset:
                char_index = min(within_group + 1, max(len(data_chars) - 1, 0))
                return group_start + char_index
        decoded_seen += decoded_count
    return len(encoded_segment)
