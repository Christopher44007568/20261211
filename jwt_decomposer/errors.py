"""Error type used by every structural and decoding failure."""

from __future__ import annotations

from typing import Any


class JWTDecompositionError(ValueError):
    """A compact JWT/JWS string cannot be decomposed exactly.

    ``offset`` is a zero-based UTF-8 byte offset in the complete compact
    input.  ``segment_offset`` is the same position relative to the raw
    segment that contains the failure.  Coordinates are populated whenever
    the failure has a lexical location.
    """

    def __init__(
        self,
        message: str,
        *,
        code: str,
        offset: int | None = None,
        segment: str | None = None,
        segment_offset: int | None = None,
        decoded_offset: int | None = None,
        expected: Any = None,
        actual: Any = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.offset = offset
        self.segment = segment
        self.segment_offset = segment_offset
        self.decoded_offset = decoded_offset
        self.expected = expected
        self.actual = actual
        self.details = dict(details or {})

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "message": str(self),
            "offset": self.offset,
            "segment": self.segment,
            "segment_offset": self.segment_offset,
            "decoded_offset": self.decoded_offset,
            "expected": self.expected,
            "actual": self.actual,
            "details": self.details,
        }


# A shorter alias for callers that prefer the component name.
JwtDecompositionError = JWTDecompositionError
JWTParseError = JWTDecompositionError
JwsParseError = JWTDecompositionError
