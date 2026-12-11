"""Independent whole-file reference for the smtpstream parser.

This is a deliberately straightforward index scanner (line endings are
resolved with an earliest-CR/LF search).  It encodes the same wire contract
as the C core but uses a different code structure; the differential fuzzer
feeds arbitrary chunkings to the compiled C parser through ctypes and
compares every message field, both byte streams and error records.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Optional

U64_MAX = (1 << 64) - 1

EOL_NONE = "none"
EOL_CRLF = "crlf"
EOL_LF = "lf"
EOL_CR = "cr"


def _next_eol(data: bytes, pos: int):
    """Return (line_content_end, eol_len, eol_kind) at/after pos.

    A CR immediately followed by LF is one CRLF ending; a lone CR or LF is
    its own ending.  With no ending left, eol_len == 0 and kind is None.
    """
    n = len(data)
    cr = data.find(b"\r", pos)
    lf = data.find(b"\n", pos)
    candidates = []
    if cr >= 0:
        candidates.append((cr, 0))
    if lf >= 0:
        candidates.append((lf, 1))
    if not candidates:
        return n, 0, None
    at, kind_hint = min(candidates, key=lambda x: x[0])
    if data[at] == b"\r"[0]:
        if at + 1 < n and data[at + 1] == b"\n"[0]:
            return at, 2, EOL_CRLF
        return at, 1, EOL_CR
    return at, 1, EOL_LF


@dataclass
class RefMessage:
    index: int
    kind: str
    status: str = "ok"  # "ok" | "truncated"
    data_start: int = 0
    marker_offset: Optional[int] = None
    end_offset: int = 0
    body: bytearray = field(default_factory=bytearray)
    decoded: bytearray = field(default_factory=bytearray)
    chunk_count: int = 1
    eol: str = EOL_NONE
    eol_mask: int = 0

    def as_dict(self):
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


@dataclass
class RefReport:
    messages: list = field(default_factory=list)
    errors: list = field(default_factory=list)

    def as_dicts(self):
        return [m.as_dict() for m in self.messages]


def _eol_bit(kind: Optional[str]) -> int:
    return {EOL_CRLF: 1 << 1, EOL_LF: 1 << 2, EOL_CR: 1 << 3}.get(kind, 0)


def _parse_data_section(data: bytes, start: int, index: int, report: RefReport):
    """Parse one dot-transparent DATA section starting at `start`.

    Returns the RefMessage (already appended to report) and the offset at
    which the next phase begins.
    """
    n = len(data)
    msg = RefMessage(index=index, kind="data", data_start=start)
    pos = start
    while True:
        content_end, eol_len, eol_kind = _next_eol(data, pos)
        line = data[pos:content_end]
        if eol_len == 0:
            # Final unterminated line at EOF.
            if line == b".":
                msg.marker_offset = pos
                msg.status = "truncated"
                msg.end_offset = n
                report.errors.append({"code": 1, "offset": n,
                                      "detail": "TRUNCATED_STREAM"})
                report.messages.append(msg)
                return msg, n
            msg.body += line
            if line.startswith(b".."):
                msg.decoded += line[1:]
            else:
                msg.decoded += line
            msg.status = "truncated"
            msg.end_offset = n
            report.errors.append({"code": 1, "offset": n,
                                  "detail": "TRUNCATED_STREAM"})
            report.messages.append(msg)
            return msg, n

        eol_bytes = data[content_end:content_end + eol_len]
        if line == b".":
            msg.marker_offset = pos
            msg.eol = eol_kind
            msg.eol_mask |= _eol_bit(eol_kind)
            msg.end_offset = content_end + eol_len
            report.messages.append(msg)
            return msg, msg.end_offset

        msg.body += line + eol_bytes
        msg.eol_mask |= _eol_bit(eol_kind)
        if line.startswith(b".."):
            msg.decoded += line[1:] + eol_bytes
        else:
            msg.decoded += line + eol_bytes
        pos = content_end + eol_len


def parse_reference(data: bytes, mode: str = "stream") -> RefReport:
    report = RefReport()
    n = len(data)

    if mode == "data":
        pos = 0
        index = 0
        while pos < n:
            _, next_pos = _parse_data_section(data, pos, index, report)
            index += 1
            if next_pos <= pos:
                break
            pos = next_pos
        return report

    pos = 0
    index = 0
    open_bdat = None  # RefMessage awaiting more BDAT chunks

    def fail_bad_bdat(offset):
        report.errors.append({"code": 2, "offset": offset,
                              "detail": "BAD_BDAT_COMMAND"})

    while pos < n:
        line_start = pos
        content_end, eol_len, _ = _next_eol(data, pos)
        raw_line = data[pos:content_end]
        after = content_end + eol_len

        stripped = raw_line.lstrip(b" \t")
        cmd_off = line_start + (len(raw_line) - len(stripped))
        # split() with no separator splits on runs of any ASCII whitespace;
        # the line ending has already been removed above.
        tokens = stripped.split()
        name = tokens[0].lower() if tokens else b""

        if name == b"data" and len(tokens) == 1:
            if open_bdat is not None:
                open_bdat.status = "truncated"
                open_bdat.end_offset = after
                report.errors.append({"code": 1, "offset": after,
                                      "detail": "TRUNCATED_STREAM"})
                open_bdat = None
            msg, next_pos = _parse_data_section(data, after, index, report)
            index += 1
            pos = next_pos
            if msg.status == "truncated":
                break
            continue

        if name == b"bdat":
            valid = len(tokens) >= 2
            size = None
            last = False
            if valid:
                size_tok = tokens[1]
                if not size_tok or any(not (48 <= b <= 57) for b in size_tok) or len(size_tok) > 20:
                    valid = False
                else:
                    size = int(size_tok)
                    if size > U64_MAX:
                        valid = False
            if valid and len(tokens) >= 3:
                if len(tokens) == 3 and tokens[2].lower() == b"last":
                    last = True
                else:
                    valid = False
            if len(tokens) > 3:
                valid = False

            if not valid:
                fail_bad_bdat(cmd_off)
                pos = after
                continue

            if open_bdat is None or open_bdat.kind != "bdat":
                msg = RefMessage(index=index, kind="bdat", data_start=after,
                                 chunk_count=0)
                index += 1
                open_bdat = msg
                report.messages.append(msg)
            open_bdat.chunk_count += 1
            payload_end = after + size
            available = data[after:min(payload_end, n)]
            open_bdat.body += available
            open_bdat.decoded += available
            if payload_end > n:
                open_bdat.status = "truncated"
                open_bdat.end_offset = n
                report.errors.append({"code": 1, "offset": n,
                                      "detail": "TRUNCATED_STREAM"})
                open_bdat = None
                pos = n
                break
            open_bdat.end_offset = payload_end
            pos = payload_end
            if last:
                open_bdat.status = "ok"
                open_bdat.eol = EOL_NONE
                open_bdat = None
            continue

        # Any other command line is skipped; an open BDAT sequence stays
        # open until its LAST chunk or end of stream (mirrors the C parser).
        pos = after

    if open_bdat is not None:
        open_bdat.status = "truncated"
        open_bdat.end_offset = n
        report.errors.append({"code": 1, "offset": n,
                              "detail": "TRUNCATED_STREAM"})

    return report
