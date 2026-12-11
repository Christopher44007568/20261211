"""Command line interface for the smtpstream Python binding.

This is a convenience frontend over the same C core used by the native
``build/smtp-stream`` CLI.  It reads a file (or stdin), feeds it in fixed
chunks, and writes a JSON report plus optional per-message dumps.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from . import Parser


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build_report(data: bytes, mode: str, chunk: int) -> dict:
    with Parser(mode=mode) as parser:
        pos = 0
        while pos < len(data):
            parser.feed(data[pos:pos + chunk])
            pos += chunk
        rc = parser.finish()
        report = parser.report()
        report["finish_rc"] = rc
        report["state_size"] = parser.state_size()
    return report


def write_dumps(report: dict, dump_dir: Path) -> None:
    dump_dir.mkdir(parents=True, exist_ok=True)
    for msg in report["messages"]:
        idx = msg["index"]
        (dump_dir / f"msg-{idx:03d}.body").write_bytes(msg["body"])
        (dump_dir / f"msg-{idx:03d}.decoded").write_bytes(msg["decoded"])


def render_json(report: dict, source: str, mode: str, chunk: int) -> dict:
    messages = []
    for m in report["messages"]:
        messages.append({
            "index": m["index"],
            "kind": m["kind"],
            "status": m["status"],
            "data_start": m["data_start"],
            "marker_offset": m["marker_offset"],
            "end_offset": m["end_offset"],
            "body_len": len(m["body"]),
            "decoded_len": len(m["decoded"]),
            "chunk_count": m["chunk_count"],
            "eol": m["eol"],
            "eol_mask": m["eol_mask"],
            "body_sha256": _sha256(m["body"]),
            "decoded_sha256": _sha256(m["decoded"]),
        })
    return {
        "tool": "smtpstream-py",
        "version": "1.0.0",
        "mode": mode,
        "input": source,
        "chunk_size": chunk,
        "parser_state_bytes": report.get("state_size"),
        "bytes": None,
        "messages": messages,
        "errors": report["errors"],
        "finish_status": {0: "OK", 1: "TRUNCATED_STREAM",
                          2: "BAD_BDAT_COMMAND", 3: "USAGE_ERROR"}.get(
            report["finish_rc"], "UNKNOWN"),
        "finish_rc": report["finish_rc"],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m smtpstream")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("parse", help="parse a stream file")
    p.add_argument("file", help="input file, or '-' for stdin")
    p.add_argument("--mode", choices=["stream", "data"], default="stream")
    p.add_argument("--chunk", type=int, default=65536)
    p.add_argument("--json", default=None, help="write JSON report to PATH")
    p.add_argument("--dump-dir", default=None)
    args = ap.parse_args(argv)

    if args.file == "-":
        data = sys.stdin.buffer.read()
        source = "<stdin>"
    else:
        data = Path(args.file).read_bytes()
        source = args.file

    report = build_report(data, args.mode, max(1, args.chunk))
    rendered = render_json(report, source, args.mode, max(1, args.chunk))
    rendered["bytes"] = len(data)

    if args.dump_dir:
        write_dumps(report, Path(args.dump_dir))

    text = json.dumps(rendered, indent=2, ensure_ascii=False)
    if args.json:
        Path(args.json).write_text(text + "\n", encoding="utf-8")
    else:
        sys.stdout.write(text + "\n")

    rc = report["finish_rc"]
    return 0 if rc == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
