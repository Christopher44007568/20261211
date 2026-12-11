#!/usr/bin/env python3
"""Independent end-to-end acceptance for the toml-stream component.

The script builds the Rust CLI, drives it through byte-oriented chunk sizes,
and compares reconstructed models with Python's standard-library TOML
reference.  It also checks absolute event spans and stable error offsets.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
from datetime import date, datetime, time, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
FIXTURE = ROOT / "tests" / "fixtures" / "contract.toml"
ARTIFACTS = ROOT / "artifacts"


def find_cargo() -> tuple[str, dict[str, str]]:
    configured = os.environ.get("CARGO")
    if configured and Path(configured).is_file():
        return configured, os.environ.copy()

    which_cargo = shutil.which("cargo")
    if which_cargo:
        env = os.environ.copy()
        probe = subprocess.run(
            [which_cargo, "--version"], capture_output=True, text=True, env=env
        )
        if probe.returncode == 0:
            return which_cargo, env

    toolchains = sorted(Path("/home/hj/.rustup/toolchains").glob("*/bin/cargo"))
    for cargo in toolchains:
        env = os.environ.copy()
        env["RUSTUP_HOME"] = "/home/hj/.rustup"
        env["CARGO_HOME"] = "/home/hj/.cargo"
        env["PATH"] = f"{cargo.parent}{os.pathsep}{env.get('PATH', '')}"
        probe = subprocess.run(
            [str(cargo), "--version"], capture_output=True, text=True, env=env
        )
        if probe.returncode == 0:
            return str(cargo), env

    if which_cargo:
        return which_cargo, os.environ.copy()
    raise RuntimeError("cargo was not found")


def build_cli() -> Path:
    cargo, env = find_cargo()
    build = subprocess.run(
        [cargo, "build", "--release", "--locked", "--bin", "toml-stream"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    if build.returncode != 0:
        sys.stderr.write(build.stdout)
        sys.stderr.write(build.stderr)
        raise AssertionError("release CLI build failed")
    executable = "toml-stream.exe" if os.name == "nt" else "toml-stream"
    cli = ROOT / "target" / "release" / executable
    if not cli.is_file():
        raise AssertionError(f"built CLI not found: {cli}")
    return cli


def run_cli(
    cli: Path,
    data: bytes,
    chunk_size: int | None = None,
    json_array: bool = False,
) -> subprocess.CompletedProcess[bytes]:
    args = [str(cli), "parse"]
    if chunk_size is not None:
        args.extend(["--chunk-size", str(chunk_size)])
    if json_array:
        args.append("--json")
    return subprocess.run(args, input=data, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def parse_jsonl(stdout: bytes) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for line_number, line in enumerate(stdout.splitlines(), 1):
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError as error:
            raise AssertionError(
                f"invalid JSON on output line {line_number}: {line!r}: {error}"
            ) from error
        events.append(event)
    return events


def parse_error(stderr: bytes) -> dict[str, Any] | None:
    text = stderr.decode("utf-8", errors="replace").strip()
    if not text:
        return None
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        # The CLI only emits one JSON error object; keep the raw text in reports.
        return {"raw_stderr": text}
    return payload.get("error", payload)


def normalize_value(value: dict[str, Any]) -> Any:
    kind = value["type"]
    if kind == "string":
        return value["value"]
    if kind == "integer":
        return int(value["value"])
    if kind == "boolean":
        return bool(value["value"])
    if kind == "float":
        if not value.get("finite", True):
            return math.nan
        return float(value["value"])
    if kind in {"offset-date-time", "local-date-time", "local-date", "local-time"}:
        raw = value["raw"]
        if kind == "local-time":
            return time.fromisoformat(raw)
        if kind == "local-date":
            return date.fromisoformat(raw)
        if raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"
        return datetime.fromisoformat(raw)
    if kind == "array":
        return [normalize_value(item) for item in value["value"]]
    if kind == "table":
        return {key: normalize_value(item) for key, item in value["entries"]}
    raise AssertionError(f"unknown event value type: {kind}")


def path_key(segment: dict[str, Any]) -> tuple[str, int | None]:
    if "key" in segment:
        return "key", segment["key"]
    return "index", int(segment["index"])


def build_model(events: list[dict[str, Any]]) -> dict[str, Any]:
    root: dict[str, Any] = {}
    for event in events:
        segments = event["path"]
        if not segments or path_key(segments[-1])[0] != "key":
            raise AssertionError(f"event path must end in a key: {event['path']}")
        current: Any = root
        for position, segment in enumerate(segments[:-1]):
            segment_kind, segment_value = path_key(segment)
            next_segment = segments[position + 1]
            next_kind, _ = path_key(next_segment)
            if segment_kind == "key":
                assert isinstance(segment_value, str)
                if next_kind == "index":
                    if segment_value not in current:
                        current[segment_value] = []
                    if not isinstance(current[segment_value], list):
                        raise AssertionError(
                            f"path changes container type at {segment_value!r}"
                        )
                else:
                    if segment_value not in current:
                        current[segment_value] = {}
                    if not isinstance(current[segment_value], dict):
                        raise AssertionError(
                            f"path changes container type at {segment_value!r}"
                        )
                current = current[segment_value]
            else:
                assert isinstance(segment_value, int)
                if not isinstance(current, list):
                    raise AssertionError("index segment follows a non-array")
                while len(current) <= segment_value:
                    current.append({})
                current = current[segment_value]
        last_kind, last_key = path_key(segments[-1])
        assert last_kind == "key" and isinstance(last_key, str)
        current[last_key] = normalize_value(event["value"])
    return root


def tomllib_loads(data: bytes) -> dict[str, Any]:
    import tomllib

    return tomllib.loads(data.decode("utf-8"))


def verify_spans(data: bytes, events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    checks = []
    for event in events:
        start = int(event["start"])
        end = int(event["end"])
        value_type = event["value"]["type"]
        if not (0 <= start < end <= len(data)):
            raise AssertionError(f"event span outside input: {event}")
        first = data[start:start + 1]
        expected_starts = {
            "string": {b'"', b"'"},
            "integer": {b"+", b"-", b"0", b"1", b"2", b"3", b"4", b"5", b"6", b"7", b"8", b"9"},
            "float": {b"+", b"-", b"0", b"1", b"2", b"3", b"4", b"5", b"6", b"7", b"8", b"9"},
            "boolean": {b"t", b"f"},
            "offset-date-time": {b"0", b"1", b"2", b"3", b"4", b"5", b"6", b"7", b"8", b"9"},
            "local-date-time": {b"0", b"1", b"2", b"3", b"4", b"5", b"6", b"7", b"8", b"9"},
            "local-date": {b"0", b"1", b"2", b"3", b"4", b"5", b"6", b"7", b"8", b"9"},
            "local-time": {b"0", b"1", b"2", b"3", b"4", b"5", b"6", b"7", b"8", b"9"},
            "array": {b"["},
            "table": {b"{"},
        }[value_type]
        if first not in expected_starts:
            raise AssertionError(
                f"value {value_type} starts at {start} with byte {first!r}: {event}"
            )
        if end < len(data):
            following = data[end]
            if following not in b" \t\r\n,#]}":
                raise AssertionError(
                    f"value end {end} is not at a token boundary; next byte {following!r}: {event}"
                )
        checks.append({"path": event["path"], "start": start, "end": end, "type": value_type})
    return checks


def check_contract(cli: Path) -> list[dict[str, Any]]:
    data = FIXTURE.read_bytes()
    whole = run_cli(cli, data)
    if whole.returncode != 0:
        raise AssertionError(
            f"contract fixture failed: rc={whole.returncode} stderr={whole.stderr!r}"
        )
    whole_stdout = whole.stdout
    whole_events = parse_jsonl(whole_stdout)
    if not whole_events:
        raise AssertionError("contract fixture produced no events")

    reconstructed = build_model(whole_events)
    reference = tomllib_loads(data)
    if reconstructed != reference:
        raise AssertionError(
            "reconstructed event model differs from tomllib\n"
            f"parser={json.dumps(reconstructed, ensure_ascii=False, default=str, indent=2)}\n"
            f"tomllib={json.dumps(reference, ensure_ascii=False, default=str, indent=2)}"
        )

    span_checks = verify_spans(data, whole_events)
    chunk_sizes = [1, 2, 3, 4, 5, 7, 8, 13, 16, 31, 64, 127, 256, 1024, 4096]
    for size in chunk_sizes:
        chunked = run_cli(cli, data, chunk_size=size)
        if chunked.returncode != 0:
            raise AssertionError(
                f"chunk size {size} failed: {chunked.stderr.decode(errors='replace')}"
            )
        if chunked.stdout != whole_stdout:
            raise AssertionError(f"JSONL output differs at fixed chunk size {size}")

    # Exhaustive single-boundary checks for a compact comment/string/array document.
    edge = (
        b"# [fake] \"x\" [[fake]]\n"
        b"key = \"a#b\\n\"\n"
        b"arr = [\n  1, # ]\n  2,\n]\n"
        b"[[row]]\nname = \"x\"\n"
    )
    edge_whole = run_cli(cli, edge)
    if edge_whole.returncode != 0:
        raise AssertionError(f"edge document failed: {edge_whole.stderr!r}")
    edge_output = edge_whole.stdout
    for split in range(1, len(edge)):
        split_run = run_cli(cli, edge, chunk_size=split)
        if split_run.returncode != 0 or split_run.stdout != edge_output:
            raise AssertionError(
                f"single split at byte {split} changed result: "
                f"rc={split_run.returncode} stderr={split_run.stderr.decode(errors='replace')}"
            )

    return [
        {"name": "contract-tomllib-model", "passed": True, "events": len(whole_events)},
        {"name": "absolute-spans", "passed": True, "events": len(span_checks)},
        {"name": "fixed-chunk-equivalence", "passed": True, "sizes": chunk_sizes},
        {"name": "exhaustive-edge-splits", "passed": True, "splits": len(edge) - 1},
    ]


ERROR_CASES: list[tuple[str, bytes, str, int]] = [
    ("duplicate-root-key", b"a = 1\na = 2\n", "DuplicateKey", 6),
    ("duplicate-dotted-last-offset", b"a.b = 1\na.b = 2\n", "DuplicateKey", 10),
    ("duplicate-inline-key", b"a = { x = 1, x = 2 }\n", "DuplicateKey", 13),
    ("duplicate-table-header", b"[a]\nx = 1\n[a]\ny = 2\n", "TableConflict", 11),
    ("value-then-table", b"a = 1\n[a]\nx = 2\n", "TableConflict", 7),
    ("array-table-then-normal-table", b"[[a]]\nx = 1\n[a]\ny = 2\n", "TableConflict", 13),
    ("integer-overflow-offset", b"value = 9223372036854775808\n", "InvalidValue", 8),
    ("unterminated-basic-string", b"title = \"abc", "Syntax", 12),
    ("newline-in-basic-string", b"title = \"abc\ndef = 2\n", "Syntax", 12),
    ("trailing-inline-comma", b"a = { x = 1, }\n", "Syntax", 13),
]


def check_errors(cli: Path) -> list[dict[str, Any]]:
    results = []
    for name, data, expected_kind, expected_offset in ERROR_CASES:
        whole = run_cli(cli, data)
        error = parse_error(whole.stderr)
        if whole.returncode != 2:
            raise AssertionError(f"{name}: expected exit 2, got {whole.returncode}")
        if not error or error.get("kind") != expected_kind:
            raise AssertionError(f"{name}: expected {expected_kind}, got {error}")
        if int(error["offset"]) != expected_offset:
            raise AssertionError(
                f"{name}: expected offset {expected_offset}, got {error['offset']}"
            )
        for chunk_size in (1, 2, 3, 7, 64):
            chunked = run_cli(cli, data, chunk_size=chunk_size)
            chunk_error = parse_error(chunked.stderr)
            if chunked.returncode != 2 or chunk_error != error or chunked.stdout != whole.stdout:
                raise AssertionError(
                    f"{name}: error/offset/prefix changed at chunk {chunk_size}: "
                    f"whole={error!r}/{whole.stdout!r}, chunk={chunk_error!r}/{chunked.stdout!r}"
                )
        results.append(
            {
                "name": name,
                "passed": True,
                "kind": expected_kind,
                "offset": expected_offset,
                "chunk_invariant": True,
            }
        )
    return results


def check_document_isolation(cli: Path) -> dict[str, Any]:
    # The CLI is one document per process.  The Rust integration test covers
    # reusing one StreamParser across finish/reset; here we verify two separate
    # processes both restart array-table indices at zero.
    document = b"[[entry]]\nvalue = 1\n"
    outputs = []
    for _ in range(2):
        run = run_cli(cli, document, chunk_size=1)
        if run.returncode != 0:
            raise AssertionError(f"document isolation CLI failed: {run.stderr!r}")
        events = parse_jsonl(run.stdout)
        expected_path = [{"key": "entry"}, {"index": 0}, {"key": "value"}]
        if events[0]["path"] != expected_path:
            raise AssertionError(f"array index did not restart: {events[0]['path']}")
        outputs.append(run.stdout)
    if outputs[0] != outputs[1]:
        raise AssertionError("separate documents produced different event traces")
    return {"name": "separate-documents-restart-namespace", "passed": True, "documents": 2}


def main() -> int:
    ARTIFACTS.mkdir(exist_ok=True)
    cli = build_cli()
    checks: list[dict[str, Any]] = []
    checks.extend(check_contract(cli))
    checks.extend(check_errors(cli))
    checks.append(check_document_isolation(cli))

    report = {
        "status": "pass",
        "check_count": len(checks),
        "python": sys.version.split()[0],
        "tomllib": True,
        "cli": str(cli.relative_to(ROOT)),
        "checks": checks,
    }
    report_path = ARTIFACTS / "acceptance-report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(f"ACCEPTANCE PASSED: {len(checks)} check groups")
    print(f"report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
