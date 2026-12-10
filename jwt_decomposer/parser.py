"""Compact JWT/JWS boundary splitting and whole-token decomposition."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable

from .codec import decode_base64url_segment
from .errors import JWTDecompositionError
from .json_codec import JsonObject, parse_json_segment

_WHITESPACE = re.compile(rb"[ \t\n\r\v\f]")


@dataclass(frozen=True, slots=True)
class Span:
    """A half-open byte range in the original compact input."""

    start: int
    end: int

    @property
    def offset(self) -> int:
        return self.start

    @property
    def length(self) -> int:
        return self.end - self.start

    def to_dict(self) -> dict[str, int]:
        return {"start": self.start, "end": self.end, "length": self.length}


@dataclass(frozen=True, slots=True)
class Decomposition:
    """The exact three compact segments and their decoded contents."""

    token: str | bytes
    header: JsonObject
    payload: JsonObject
    signature: str
    signature_bytes: bytes
    header_segment: str
    payload_segment: str
    signature_segment: str
    header_span: Span
    payload_span: Span
    signature_span: Span
    dot_offsets: tuple[int, int]
    valid_padding_accepted: bool = True

    @property
    def header_fields(self) -> JsonObject:
        return self.header

    @property
    def claims(self) -> JsonObject:
        return self.payload

    @property
    def duplicate_header_fields(self) -> tuple[str, ...]:
        return self.header.duplicate_keys

    @property
    def duplicate_claims(self) -> tuple[str, ...]:
        return self.payload.duplicate_keys

    def get_header_value(self, name: str, default: Any = None) -> Any:
        return self.header.get(name, default)

    def get_claim(self, name: str, default: Any = None) -> Any:
        return self.payload.get(name, default)

    def to_dict(self, *, include_pairs: bool = True) -> dict[str, Any]:
        token_text = (
            self.token.decode("utf-8", errors="replace")
            if isinstance(self.token, bytes)
            else self.token
        )
        result: dict[str, Any] = {
            "token": token_text,
            "header": self.header.as_plain(),
            "payload": self.payload.as_plain(),
            "signature": self.signature,
            "signature_bytes_hex": self.signature_bytes.hex(),
            "header_segment": self.header_segment,
            "payload_segment": self.payload_segment,
            "signature_segment": self.signature_segment,
            "header_range": self.header_span.to_dict(),
            "payload_range": self.payload_span.to_dict(),
            "signature_range": self.signature_span.to_dict(),
            "dot_offsets": list(self.dot_offsets),
            "duplicate_header_fields": list(self.duplicate_header_fields),
            "duplicate_claims": list(self.duplicate_claims),
            "valid_padding_accepted": self.valid_padding_accepted,
        }
        if include_pairs:
            result["header_pairs"] = list(self.header.pairs)
            result["payload_pairs"] = list(self.payload.pairs)
        return result


@dataclass(frozen=True, slots=True)
class StreamOutcome:
    """One whitespace-delimited token result from a byte stream."""

    index: int
    start: int
    end: int
    token: bytes
    ok: bool
    decomposition: Decomposition | None = None
    error: JWTDecompositionError | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "start": self.start,
            "end": self.end,
            "token": self.token.decode("utf-8", errors="replace"),
            "ok": self.ok,
            "decomposition": (
                self.decomposition.to_dict() if self.decomposition is not None else None
            ),
            "error": self.error.to_dict() if self.error is not None else None,
        }


def _coerce_bytes(token: str | bytes | bytearray | memoryview) -> bytes:
    if isinstance(token, str):
        return token.encode("utf-8")
    if isinstance(token, (bytes, bytearray, memoryview)):
        return bytes(token)
    raise TypeError(
        "JWT token must be str, bytes, bytearray, or memoryview; "
        f"got {type(token).__name__}"
    )


def _dot_offsets(data: bytes) -> list[int]:
    offsets: list[int] = []
    search_from = 0
    while True:
        position = data.find(b".", search_from)
        if position < 0:
            return offsets
        offsets.append(position)
        search_from = position + 1


def _decompose_bytes(
    data: bytes,
    *,
    original: str | bytes,
    base_offset: int,
    accept_valid_padding: bool,
    allow_empty_signature: bool,
    max_token_bytes: int | None,
) -> Decomposition:
    if max_token_bytes is not None and len(data) > max_token_bytes:
        raise JWTDecompositionError(
            f"Token is {len(data)} bytes, exceeding max_token_bytes={max_token_bytes}",
            code="token_too_large",
            offset=base_offset + len(data),
            expected=f"<= {max_token_bytes} bytes",
            actual=len(data),
        )

    dots = _dot_offsets(data)
    if not dots:
        if not data:
            raise JWTDecompositionError(
                "Compact JWT/JWS token is empty",
                code="empty_token",
                offset=base_offset,
                segment="token",
            )
        raise JWTDecompositionError(
            "Compact JWT/JWS must contain three dot-separated segments; no dot was found",
            code="missing_segments",
            offset=base_offset + len(data),
            segment="token",
            expected=3,
            actual=1,
            details={"present_segments": [data.decode("utf-8", errors="replace")]},
        )

    if len(dots) == 1:
        raise JWTDecompositionError(
            "Compact JWT/JWS must contain header.payload.signature; "
            "the signature delimiter is missing",
            code="missing_signature_segment",
            offset=base_offset + len(data),
            segment="signature",
            expected=3,
            actual=2,
            details={"dot_offsets": [base_offset + dots[0]]},
        )

    if len(dots) > 2:
        extra_dot = dots[2]
        signature_start = dots[1] + 1
        raise JWTDecompositionError(
            "Signature segment must run to end of token and cannot contain a dot; "
            "an extra segment boundary was found",
            code="too_many_segments",
            offset=base_offset + extra_dot,
            segment="signature",
            segment_offset=extra_dot - signature_start,
            expected=3,
            actual=len(dots) + 1,
            details={
                "dot_offsets": [base_offset + position for position in dots],
                "first_extra_dot": base_offset + extra_dot,
            },
        )

    header_dot, payload_dot = dots
    header_start = 0
    header_end = header_dot
    payload_start = header_dot + 1
    payload_end = payload_dot
    signature_start = payload_dot + 1
    signature_end = len(data)

    header_raw = data[header_start:header_end]
    payload_raw = data[payload_start:payload_end]
    signature_raw = data[signature_start:signature_end]

    header_bytes = decode_base64url_segment(
        header_raw,
        segment_name="header",
        segment_start=base_offset + header_start,
    )
    header = parse_json_segment(
        header_bytes,
        segment_name="header",
        segment_start=base_offset + header_start,
        encoded_segment=header_raw,
    )

    payload_bytes = decode_base64url_segment(
        payload_raw,
        segment_name="payload",
        segment_start=base_offset + payload_start,
    )
    payload = parse_json_segment(
        payload_bytes,
        segment_name="payload",
        segment_start=base_offset + payload_start,
        encoded_segment=payload_raw,
    )

    signature_bytes = decode_base64url_segment(
        signature_raw,
        segment_name="signature",
        segment_start=base_offset + signature_start,
    )
    if not signature_raw and not allow_empty_signature:
        raise JWTDecompositionError(
            "Signature segment is empty",
            code="empty_signature",
            offset=base_offset + signature_start,
            segment="signature",
            segment_offset=0,
            expected="non-empty Base64URL signature",
            actual="",
        )

    return Decomposition(
        token=original,
        header=header,
        payload=payload,
        signature=signature_raw.decode("ascii"),
        signature_bytes=signature_bytes,
        header_segment=header_raw.decode("ascii"),
        payload_segment=payload_raw.decode("ascii"),
        signature_segment=signature_raw.decode("ascii"),
        header_span=Span(base_offset + header_start, base_offset + header_end),
        payload_span=Span(base_offset + payload_start, base_offset + payload_end),
        signature_span=Span(base_offset + signature_start, base_offset + signature_end),
        dot_offsets=(base_offset + header_dot, base_offset + payload_dot),
        valid_padding_accepted=accept_valid_padding,
    )


def decompose(
    token: str | bytes | bytearray | memoryview,
    *,
    accept_valid_padding: bool = True,
    allow_empty_signature: bool = True,
    max_token_bytes: int | None = None,
) -> Decomposition:
    """Decompose one complete compact token.

    The returned ranges and error offsets use UTF-8 byte coordinates in the
    supplied input.  Valid JWT/JWS compact strings are ASCII, so these are
    also the ordinary character offsets for valid tokens.
    """
    data = _coerce_bytes(token)
    return _decompose_bytes(
        data,
        original=token if isinstance(token, str) else data,
        base_offset=0,
        accept_valid_padding=accept_valid_padding,
        allow_empty_signature=allow_empty_signature,
        max_token_bytes=max_token_bytes,
    )


# Explicit JWS-oriented aliases.  JWT compact serialization and JWS compact
# serialization use the same three-part wire shape for this decomposer.
parse_jwt = decompose
decompose_jws = decompose
parse_jws = decompose


class JwtDecomposer:
    """Stateless component with configurable strictness."""

    def __init__(
        self,
        *,
        accept_valid_padding: bool = True,
        allow_empty_signature: bool = True,
        max_token_bytes: int | None = None,
    ) -> None:
        self.accept_valid_padding = accept_valid_padding
        self.allow_empty_signature = allow_empty_signature
        self.max_token_bytes = max_token_bytes

    def decompose(
        self, token: str | bytes | bytearray | memoryview
    ) -> Decomposition:
        return decompose(
            token,
            accept_valid_padding=self.accept_valid_padding,
            allow_empty_signature=self.allow_empty_signature,
            max_token_bytes=self.max_token_bytes,
        )

    def parse(self, token: str | bytes | bytearray | memoryview) -> Decomposition:
        return self.decompose(token)


JwsDecomposer = JwtDecomposer
CompactJwtDecomposer = JwtDecomposer


class IncrementalDecomposer:
    """Accumulate one token across arbitrary chunks and parse at finish.

    Buffering until the complete encoded token is available is intentional.
    It makes chunked and whole-input results use exactly the same boundary
    and offset logic.
    """

    def __init__(
        self,
        *,
        accept_valid_padding: bool = True,
        allow_empty_signature: bool = True,
        max_token_bytes: int | None = None,
    ) -> None:
        self._buffer = bytearray()
        self._finished = False
        self._options = {
            "accept_valid_padding": accept_valid_padding,
            "allow_empty_signature": allow_empty_signature,
            "max_token_bytes": max_token_bytes,
        }

    def feed(self, chunk: str | bytes | bytearray | memoryview) -> None:
        if self._finished:
            raise RuntimeError("Cannot feed an IncrementalDecomposer after finish()")
        self._buffer.extend(_coerce_bytes(chunk))

    def finish(self) -> Decomposition:
        if self._finished:
            raise RuntimeError("IncrementalDecomposer.finish() can only be called once")
        self._finished = True
        data = bytes(self._buffer)
        return _decompose_bytes(
            data,
            original=data,
            base_offset=0,
            **self._options,
        )

    @property
    def buffered_bytes(self) -> int:
        return len(self._buffer)


class StreamJwtDecomposer:
    """Split a whitespace-delimited sequence of compact tokens.

    Each token is parsed independently.  A malformed padding or boundary in
    one token only produces a :class:`StreamOutcome` for that token and can
    never change the slice used for the following token.
    """

    def __init__(
        self,
        *,
        accept_valid_padding: bool = True,
        allow_empty_signature: bool = True,
        max_token_bytes: int | None = None,
    ) -> None:
        self._buffer = bytearray()
        self._absolute_offset = 0
        self._token_index = 0
        self._options = {
            "accept_valid_padding": accept_valid_padding,
            "allow_empty_signature": allow_empty_signature,
            "max_token_bytes": max_token_bytes,
        }

    def feed(self, chunk: str | bytes | bytearray | memoryview) -> list[StreamOutcome]:
        self._buffer.extend(_coerce_bytes(chunk))
        outcomes: list[StreamOutcome] = []
        while True:
            match = _WHITESPACE.search(self._buffer)
            if match is None:
                break
            separator_position = match.start()
            token = bytes(self._buffer[:separator_position])
            start = self._absolute_offset
            if token:
                outcomes.append(self._process_token(token, start))
            del self._buffer[: separator_position + 1]
            self._absolute_offset += separator_position + 1
        return outcomes

    def finish(self) -> list[StreamOutcome]:
        outcomes: list[StreamOutcome] = []
        if self._buffer:
            token = bytes(self._buffer)
            start = self._absolute_offset
            outcomes.append(self._process_token(token, start))
            self._absolute_offset += len(token)
            self._buffer.clear()
        return outcomes

    def _process_token(self, token: bytes, start: int) -> StreamOutcome:
        index = self._token_index
        self._token_index += 1
        try:
            decomposition = _decompose_bytes(
                token,
                original=token,
                base_offset=start,
                **self._options,
            )
        except JWTDecompositionError as exc:
            return StreamOutcome(
                index=index,
                start=start,
                end=start + len(token),
                token=token,
                ok=False,
                error=exc,
            )
        return StreamOutcome(
            index=index,
            start=start,
            end=start + len(token),
            token=token,
            ok=True,
            decomposition=decomposition,
        )


def parse_stream(
    source: str | bytes | Iterable[str | bytes | bytearray | memoryview],
    *,
    accept_valid_padding: bool = True,
    allow_empty_signature: bool = True,
    max_token_bytes: int | None = None,
) -> list[StreamOutcome]:
    """Parse a complete whitespace-delimited stream or an iterable of chunks."""
    parser = StreamJwtDecomposer(
        accept_valid_padding=accept_valid_padding,
        allow_empty_signature=allow_empty_signature,
        max_token_bytes=max_token_bytes,
    )
    outcomes: list[StreamOutcome] = []
    if isinstance(source, (str, bytes, bytearray, memoryview)):
        outcomes.extend(parser.feed(source))
    else:
        for chunk in source:
            outcomes.extend(parser.feed(chunk))
    outcomes.extend(parser.finish())
    return outcomes


def parse_chunks(
    chunks: Iterable[str | bytes | bytearray | memoryview],
    **options: Any,
) -> list[StreamOutcome]:
    """Parse arbitrary chunks of one whitespace-delimited token stream."""
    return parse_stream(chunks, **options)


def decompose_many(
    tokens: Iterable[str | bytes | bytearray | memoryview],
    *,
    raise_on_error: bool = False,
    **options: Any,
) -> list[Decomposition | JWTDecompositionError]:
    """Decompose an explicit token list, preserving token order and identity."""
    results: list[Decomposition | JWTDecompositionError] = []
    for token in tokens:
        try:
            results.append(decompose(token, **options))
        except JWTDecompositionError as exc:
            if raise_on_error:
                raise
            results.append(exc)
    return results
