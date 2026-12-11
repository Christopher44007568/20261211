#!/usr/bin/env python3
"""Black-box CLI contract tests for build/smtp-stream and python -m smtpstream."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT))

from smtp_oracle import parse_reference  # noqa: E402

NATIVE = ROOT / "build" / "smtp-stream"

CASE_A = (
    b"DATA\r\n"
    b"Subject: demo\r\n"
    b"Hello world\r\n"
    b"..stuffed dot\r\n"
    b".\r\n"
    b"MAIL FROM:<a@example.com>\r\n"
    b"RCPT TO:<b@example.com>\r\n"
    b"BDAT 6 LAST\r\n"
    b"abcDEF"
    b"DATA\n"
    b"line one\n"
    b"..leading\n"
    b".\n"
)
CASE_TRUNC = b"DATA\r\nabc\r\n."
CASE_DATA_ONLY = b"a\r\n.\r\n..b\n.\n"


def ensure_native():
    if not NATIVE.exists():
        subprocess.run(["make", "-C", str(ROOT), "build/smtp-stream"],
                       check=True)
    assert NATIVE.exists(), "native CLI missing"


def run_native(args, input_bytes=None):
    return subprocess.run([str(NATIVE), *args], cwd=ROOT,
                          input=input_bytes, capture_output=True)


def assert_report_matches_oracle(report, data, mode):
    ref = parse_reference(data, mode=mode)
    msgs = report["messages"]
    assert len(msgs) == len(ref.messages), (
        f"message count cli={len(msgs)} ref={len(ref.messages)}")
    for got, want in zip(msgs, ref.messages):
        assert got["index"] == want.index
        assert got["kind"] == want.kind, (got["kind"], want.kind)
        assert got["status"] == want.status, (got["status"], want.status)
        assert got["data_start"] == want.data_start
        assert got["marker_offset"] == want.marker_offset, (
            got["marker_offset"], want.marker_offset)
        assert got["end_offset"] == want.end_offset
        assert got["chunk_count"] == want.chunk_count
        assert got["eol"] == want.eol
        assert got["body_len"] == len(want.body)
        assert got["decoded_len"] == len(want.decoded)


def test_native_file_and_dumps():
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        f = td / "caseA.bin"
        f.write_bytes(CASE_A)
        report_path = td / "report.json"
        dump = td / "dump"
        proc = run_native(["parse", str(f), "--mode", "stream", "--chunk", "7",
                           "--json", str(report_path), "--dump-dir", str(dump)])
        assert proc.returncode == 0, proc.stderr.decode()
        report = json.loads(report_path.read_text())
        assert report["finish_status"] == "OK", report
        assert report["parser_state_bytes"] < 64 * 1024
        assert_report_matches_oracle(report, CASE_A, "stream")
        ref = parse_reference(CASE_A, "stream")
        for m in ref.messages:
            body = (dump / f"msg-{m.index:03d}.body").read_bytes()
            dec = (dump / f"msg-{m.index:03d}.decoded").read_bytes()
            assert body == bytes(m.body), f"dump body msg {m.index}"
            assert dec == bytes(m.decoded), f"dump decoded msg {m.index}"


def test_native_stdin_stdout():
    proc = run_native(["parse", "-", "--mode", "stream"], input_bytes=CASE_A)
    assert proc.returncode == 0, proc.stderr.decode()
    report = json.loads(proc.stdout.decode())
    assert_report_matches_oracle(report, CASE_A, "stream")


def test_truncated_exit_code():
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        f = td / "trunc.bin"
        f.write_bytes(CASE_TRUNC)
        report_path = td / "r.json"
        proc = run_native(["parse", str(f), "--json", str(report_path)])
        assert proc.returncode == 2, proc.returncode
        report = json.loads(report_path.read_text())
        assert report["finish_status"] == "TRUNCATED_STREAM"
        m = report["messages"][0]
        assert m["status"] == "truncated"
        assert m["marker_offset"] == len(CASE_TRUNC) - 1
        assert b"TRUNCATED" in proc.stderr


def test_data_only_mode():
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        f = td / "dataonly.bin"
        f.write_bytes(CASE_DATA_ONLY)
        proc = run_native(["parse", str(f), "--mode", "data",
                           "--json", str(td / "r.json")])
        assert proc.returncode == 0, proc.stderr.decode()
        report = json.loads((td / "r.json").read_text())
        assert len(report["messages"]) == 2
        assert report["messages"][0]["marker_offset"] == 3
        assert report["messages"][1]["marker_offset"] == 10


def test_version():
    proc = run_native(["--version"])
    assert proc.returncode == 0
    assert proc.stdout.decode().startswith("smtp-stream 1.0.0")


def test_python_module_cli():
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        f = td / "caseA.bin"
        f.write_bytes(CASE_A)
        report_path = td / "py.json"
        env = dict(os.environ, PYTHONPATH=str(ROOT))
        proc = subprocess.run(
            [sys.executable, "-m", "smtpstream", "parse", str(f),
             "--chunk", "13", "--json", str(report_path)],
            cwd=ROOT, capture_output=True, env=env)
        assert proc.returncode == 0, proc.stderr.decode()
        report = json.loads(report_path.read_text())
        assert report["tool"] == "smtpstream-py"
        assert_report_matches_oracle({
            "messages": [{
                "index": m["index"], "kind": m["kind"], "status": m["status"],
                "data_start": m["data_start"], "marker_offset": m["marker_offset"],
                "end_offset": m["end_offset"], "chunk_count": m["chunk_count"],
                "eol": m["eol"], "body_len": m["body_len"],
                "decoded_len": m["decoded_len"]} for m in report["messages"]]},
            CASE_A, "stream")
        for m in report["messages"]:
            assert len(m["body_sha256"]) == 64


def main():
    ensure_native()
    tests = [
        test_native_file_and_dumps,
        test_native_stdin_stdout,
        test_truncated_exit_code,
        test_data_only_mode,
        test_version,
        test_python_module_cli,
    ]
    for t in tests:
        try:
            t()
            print(f"[cli] PASS {t.__name__}")
        except Exception:
            print(f"[cli] FAIL {t.__name__}")
            raise
    print("ALL CLI TESTS PASSED")


if __name__ == "__main__":
    main()
