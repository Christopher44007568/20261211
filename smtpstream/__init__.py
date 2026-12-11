"""smtpstream: incremental SMTP DATA / BDAT parser (C11 core, ctypes binding).

Typical streaming use::

    from smtpstream import Parser
    p = Parser(mode="stream")
    for chunk in socket_chunks:
        p.feed(chunk)
    rc = p.finish()
    for msg in p.messages:
        print(msg["index"], msg["kind"], msg["marker_offset"], msg["body"])

The C core never buffers a whole message; the Python collector here only
accumulates bytes for offline comparison / CLI convenience.  Callers that
want zero-copy should use the callback API directly (see ``Parser`` hooks).
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass, field
from typing import Callable, Optional

from ._native import load_library

__version__ = "1.0.0"

MODE_STREAM = 0
MODE_DATA_ONLY = 1

STATUS_OK = 0
STATUS_TRUNCATED = 1
STATUS_BAD_BDAT = 2
STATUS_USAGE = 3

EOL_NAMES = {0: "none", 1: "crlf", 2: "lf", 3: "cr"}

_RUNTIME = None


def _runtime():
    global _RUNTIME
    if _RUNTIME is None:
        _RUNTIME = load_library()
    return _RUNTIME


@dataclass
class Message:
    index: int
    kind: str
    status: str = "ok"
    data_start: int = 0
    marker_offset: Optional[int] = None
    end_offset: int = 0
    body: bytearray = field(default_factory=bytearray)
    decoded: bytearray = field(default_factory=bytearray)
    chunk_count: int = 1
    eol: str = "none"
    eol_mask: int = 0

    def to_dict(self):
        return {
            "index": self.index,
            "kind": self.kind,
            "status": self.status,
            "data_start": self.data_start,
            "marker_offset": self.marker_offset,
            "end_offset": self.end_offset,
            "body": bytes(self.body),
            "decoded": bytes(self.decoded),
            "chunk_count": self.chunk_count,
            "eol": self.eol,
            "eol_mask": self.eol_mask,
        }


class Parser:
    """Streaming parser for one SMTP connection."""

    def __init__(self, mode: str = "stream",
                 on_body: Optional[Callable] = None,
                 on_decoded: Optional[Callable] = None,
                 on_message: Optional[Callable] = None,
                 on_error: Optional[Callable] = None):
        lib, SmtpMessage, Callbacks, cb_types = _runtime()
        body_cb_type, begin_cb_type, error_cb_type = cb_types
        self._lib = lib
        self._SmtpMessage = SmtpMessage
        self.messages: list[Message] = []
        self.errors: list[dict] = []
        self.finish_rc: Optional[int] = None
        self._external_body = on_body
        self._external_decoded = on_decoded
        self._external_message = on_message
        self._external_error = on_error

        def make_record(m):
            idx = int(m.contents.index)
            while len(self.messages) <= idx:
                self.messages.append(Message(index=len(self.messages), kind="data"))
            return self.messages[idx]

        def body_cb(user, msg_ptr, data_ptr, n):
            m = msg_ptr.contents
            rec = make_record(msg_ptr)
            chunk = ctypes.string_at(data_ptr, n) if n else b""
            rec.body += chunk
            if self._external_body:
                self._external_body(rec.to_dict(), chunk)

        def decoded_cb(user, msg_ptr, data_ptr, n):
            m = msg_ptr.contents
            rec = make_record(msg_ptr)
            chunk = ctypes.string_at(data_ptr, n) if n else b""
            rec.decoded += chunk
            if self._external_decoded:
                self._external_decoded(rec.to_dict(), chunk)

        def begin_cb(user, msg_ptr):
            m = msg_ptr.contents
            rec = make_record(msg_ptr)
            rec.kind = "bdat" if m.kind == 2 else "data"

        def end_cb(user, msg_ptr):
            m = msg_ptr.contents
            rec = make_record(msg_ptr)
            rec.kind = "bdat" if m.kind == 2 else "data"
            rec.status = "truncated" if m.status == STATUS_TRUNCATED else "ok"
            rec.data_start = int(m.data_start)
            rec.marker_offset = None if m.marker_offset == (1 << 64) - 1 else int(m.marker_offset)
            rec.end_offset = int(m.end_offset)
            rec.chunk_count = int(m.chunk_count)
            rec.eol = EOL_NAMES.get(int(m.terminator_eol), "none")
            rec.eol_mask = int(m.eol_mask)
            if self._external_message:
                self._external_message(rec.to_dict())

        def error_cb(user, code, offset, detail):
            item = {"code": int(code), "offset": int(offset),
                    "detail": detail.decode() if detail else ""}
            self.errors.append(item)
            if self._external_error:
                self._external_error(item)

        self._c_body = body_cb_type(body_cb)
        self._c_decoded = body_cb_type(decoded_cb)
        self._c_begin = begin_cb_type(begin_cb)
        self._c_end = begin_cb_type(end_cb)
        self._c_error = error_cb_type(error_cb)

        self._cb = Callbacks()
        self._cb.on_body = self._c_body
        self._cb.on_decoded = self._c_decoded
        self._cb.on_message_begin = self._c_begin
        self._cb.on_message_end = self._c_end
        self._cb.on_error = self._c_error
        self._cb.user = None

        mode_int = MODE_DATA_ONLY if mode == "data" else MODE_STREAM
        self._ptr = lib.smtp_new(ctypes.byref(self._cb), mode_int)
        if not self._ptr:
            raise RuntimeError("smtp_new failed")

    def feed(self, data: bytes) -> int:
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise TypeError("data must be bytes-like")
        return self._lib.smtp_feed(self._ptr, bytes(data), len(data))

    def finish(self) -> int:
        self.finish_rc = self._lib.smtp_finish(self._ptr)
        return self.finish_rc

    def state_size(self) -> int:
        return int(self._lib.smtp_state_size())

    def close(self):
        if getattr(self, "_ptr", None):
            self._lib.smtp_free(self._ptr)
            self._ptr = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def report(self) -> dict:
        return {"messages": [m.to_dict() for m in self.messages],
                "errors": list(self.errors), "finish_rc": self.finish_rc}


def parse_chunks(data: bytes, mode: str = "stream",
                 chunk_sizes: Optional[list[int]] = None) -> dict:
    """Drive the C parser with an explicit chunk plan and return its report.

    ``chunk_sizes`` lists the size of each feed; the final remainder is fed
    as one chunk.  ``None`` means a single feed of the whole buffer.
    """
    with Parser(mode=mode) as p:
        if chunk_sizes is None:
            p.feed(data)
        else:
            pos = 0
            for size in chunk_sizes:
                if size <= 0:
                    continue
                p.feed(data[pos:pos + size])
                pos += size
            if pos < len(data):
                p.feed(data[pos:])
        rc = p.finish()
        rep = p.report()
        rep["finish_rc"] = rc
        rep["state_size"] = p.state_size()
        return rep
