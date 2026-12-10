#!/usr/bin/env python3
"""Independent differential acceptance for the C++ Bencode parser.

This script uses only the Python standard library. It has its own recursive
Bencode reference with explicit ranges and ordered dictionary entries, then
drives the shipped C++ CLI through several chunk sizes.
"""

from __future__ import annotations

import base64
import json
import random
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build"
CLI = BUILD / "bencode"
BENCH = BUILD / "bencode-bench"
ARTIFACTS = ROOT / "artifacts"


class ReferenceError(Exception):
    def __init__(self, code: str, offset: int, message: str):
        super().__init__(message)
        self.code = code
        self.offset = offset
        self.message = message


class ReferenceParser:
    """Small independent recursive parser used as the acceptance oracle."""

    def __init__(self, data: bytes, reject_duplicates: bool = False):
        self.data = data
        self.n = len(data)
        self.pos = 0
        self.reject_duplicates = reject_duplicates
        self.duplicates: list[dict[str, Any]] = []

    def parse(self) -> dict[str, Any]:
        if self.n == 0:
            raise ReferenceError("empty_input", 0, "empty input")
        root = self.parse_value()
        if self.pos != self.n:
            raise ReferenceError("trailing_data", self.pos, "trailing bytes")
        return root

    def parse_value(self) -> dict[str, Any]:
        if self.pos >= self.n:
            raise ReferenceError("unexpected_eof", self.n, "unexpected EOF")
        byte = self.data[self.pos]
        if byte == ord("i"):
            return self.parse_integer()
        if 48 <= byte <= 57:
            return self.parse_string()
        if byte == ord("l"):
            return self.parse_list()
        if byte == ord("d"):
            return self.parse_dict()
        if byte == ord("e"):
            raise ReferenceError("unexpected_end_marker", self.pos, "unexpected e")
        raise ReferenceError("invalid_byte", self.pos, f"invalid byte {byte:#x}")

    def parse_integer(self) -> dict[str, Any]:
        start = self.pos
        self.pos += 1  # consume 'i'
        negative = False
        if self.pos < self.n and self.data[self.pos] == ord("-"):
            negative = True
            self.pos += 1

        digits_start = self.pos
        while self.pos < self.n and 48 <= self.data[self.pos] <= 57:
            self.pos += 1
        digits = self.data[digits_start:self.pos]

        if self.pos >= self.n:
            raise ReferenceError("unexpected_eof", self.n, "integer truncated")
        if not digits:
            raise ReferenceError("invalid_integer", self.pos, "missing integer digits")

        if negative and digits[0] == ord("0"):
            raise ReferenceError("invalid_integer", digits_start, "negative zero")
        if not negative and len(digits) > 1 and digits[0] == ord("0"):
            raise ReferenceError("invalid_integer", digits_start + 1, "leading zero")

        if self.data[self.pos] != ord("e"):
            raise ReferenceError("invalid_integer", self.pos, "bad integer terminator")

        end = self.pos + 1
        self.pos = end
        text = ("-" if negative else "") + digits.decode("ascii")
        return {
            "type": "integer",
            "range": [start, end],
            "text": text,
            "value": int(text),
        }

    def parse_string(self) -> dict[str, Any]:
        start = self.pos
        digits_start = self.pos
        while self.pos < self.n and 48 <= self.data[self.pos] <= 57:
            self.pos += 1
        if self.pos >= self.n:
            raise ReferenceError("unexpected_eof", self.n, "missing string colon")
        if self.data[self.pos] != ord(":"):
            raise ReferenceError("invalid_string_length", self.pos, "missing colon")
        length = int(self.data[digits_start:self.pos])
        self.pos += 1  # consume ':'
        payload_start = self.pos
        if length > self.n - self.pos:
            raise ReferenceError("string_truncated", self.n, "string payload truncated")
        payload = self.data[self.pos:self.pos + length]
        self.pos += length
        return {
            "type": "string",
            "range": [start, self.pos],
            "bytes": payload,
        }

    def parse_list(self) -> dict[str, Any]:
        start = self.pos
        self.pos += 1  # consume 'l'
        items: list[dict[str, Any]] = []
        while True:
            if self.pos >= self.n:
                raise ReferenceError("unexpected_eof", self.n, "list truncated")
            if self.data[self.pos] == ord("e"):
                self.pos += 1
                return {"type": "list", "range": [start, self.pos], "items": items}
            items.append(self.parse_value())

    def parse_dict(self) -> dict[str, Any]:
        start = self.pos
        self.pos += 1  # consume 'd'
        entries: list[dict[str, Any]] = []
        previous_key: bytes | None = None

        while True:
            if self.pos >= self.n:
                raise ReferenceError("unexpected_eof", self.n, "dict truncated")
            if self.data[self.pos] == ord("e"):
                self.pos += 1
                return {"type": "dict", "range": [start, self.pos], "entries": entries}

            key_start = self.pos
            key_leading = self.data[self.pos]
            if not (48 <= key_leading <= 57):
                raise ReferenceError(
                    "dict_key_not_string", key_start, "dictionary key must be a byte string"
                )
            key_node = self.parse_value()
            if key_node["type"] != "string":
                raise ReferenceError(
                    "dict_key_not_string", key_start, "key is not string"
                )

            key = key_node["bytes"]
            key_range = key_node["range"]
            duplicate = False
            if previous_key is not None:
                if key < previous_key:
                    raise ReferenceError("dict_key_order", key_range[0], "keys out of order")
                if key == previous_key:
                    if self.reject_duplicates:
                        raise ReferenceError("duplicate_key", key_range[0], "duplicate key")
                    duplicate = True
                    self.duplicates.append(
                        {"key": key, "key_range": key_range, "entry_index": len(entries)}
                    )
            previous_key = key

            if self.pos < self.n and self.data[self.pos] == ord("e"):
                raise ReferenceError("dict_value_expected", self.pos, "missing dict value")
            value = self.parse_value()
            entries.append(
                {
                    "key": key,
                    "key_range": key_range,
                    "value": value,
                    "duplicate": duplicate,
                }
            )


def encode_string(value: bytes) -> bytes:
    return str(len(value)).encode("ascii") + b":" + value


def encode_integer(value: int) -> bytes:
    return b"i" + str(value).encode("ascii") + b"e"


def generate_value(rng: random.Random, depth: int = 0) -> bytes:
    max_kind = 2 if depth >= 5 else 4
    kind = rng.randrange(max_kind)
    if kind == 0:
        choice = rng.randrange(8)
        if choice == 0:
            return b"i0e"
        if choice == 1:
            return b"i-1e"
        if choice == 2:
            return encode_integer(rng.randint(-10_000, 10_000))
        if choice == 3:
            return b"i-9223372036854775808e"
        if choice == 4:
            return b"i9223372036854775807e"
        if choice == 5:
            return encode_integer(rng.randint(-2**80, 2**80))
        if choice == 6:
            return b"i" + str(rng.randrange(0, 10**30)).encode() + b"e"
        return b"i-123456789012345678901234567890e"
    if kind == 1:
        length = rng.randrange(0, 64)
        return encode_string(rng.randbytes(length))
    if kind == 2 and depth < 6:
        return b"l" + b"".join(generate_value(rng, depth + 1) for _ in range(rng.randrange(6))) + b"e"
    if depth < 6:
        keys = [rng.randbytes(rng.randrange(0, 12)) for _ in range(rng.randrange(6))]
        keys.sort()
        if keys and rng.randrange(3) == 0:
            keys.append(keys[0])
            keys.sort()
        body = b""
        for key in keys:
            body += encode_string(key) + generate_value(rng, depth + 1)
        return b"d" + body + b"e"
    return encode_string(rng.randbytes(rng.randrange(0, 20)))


def normalize_cpp_node(node: dict[str, Any]) -> tuple[Any, ...]:
    node_type = node["type"]
    start = node["range"]["begin"]
    end = node["range"]["end"]
    if node_type == "integer":
        return ("i", node["integer_text"], [start, end])
    if node_type == "string":
        return ("s", base64.b64decode(node["data_b64"]), [start, end])
    if node_type == "list":
        return (
            "l",
            [normalize_cpp_node(item) for item in node["items"]],
            [start, end],
        )
    entries = []
    for entry in node["entries"]:
        key = base64.b64decode(entry["key_b64"])
        key_range = [entry["key_range"]["begin"], entry["key_range"]["end"]]
        entries.append(
            (key, key_range, normalize_cpp_node(entry["value"]), bool(entry["duplicate"]))
        )
    return ("d", entries, [start, end])


def normalize_ref_node(node: dict[str, Any]) -> tuple[Any, ...]:
    node_type = node["type"]
    if node_type == "integer":
        return ("i", node["text"], node["range"])
    if node_type == "string":
        return ("s", node["bytes"], node["range"])
    if node_type == "list":
        return ("l", [normalize_ref_node(item) for item in node["items"]], node["range"])
    entries = [
        (entry["key"], entry["key_range"], normalize_ref_node(entry["value"]), entry["duplicate"])
        for entry in node["entries"]
    ]
    return ("d", entries, node["range"])


def run_cli(path: Path, chunk_size: int | None = None, extra: list[str] | None = None):
    command = [str(CLI), "parse", str(path)]
    if chunk_size is not None:
        command.append(f"--chunk-size={chunk_size}")
    command.extend(extra or [])
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    try:
        payload = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise AssertionError(
            f"CLI did not emit JSON for {path}: rc={completed.returncode} "
            f"stdout={completed.stdout[:500]!r} stderr={completed.stderr[:500]!r}"
        ) from exc
    return completed.returncode, payload, completed.stderr


def check_valid_sample(data: bytes, chunk_sizes: list[int], failures: list[str], counters: dict[str, int]):
    parser = ReferenceParser(data)
    try:
        expected_root = parser.parse()
        expected = normalize_ref_node(expected_root)
    except ReferenceError as exc:
        failures.append(f"acceptance oracle rejected supposedly valid sample {data[:160]!r}: {exc.code}@{exc.offset}")
        return
    expected_duplicates = [
        (item["key"], item["key_range"], item["entry_index"]) for item in parser.duplicates
    ]

    with tempfile.NamedTemporaryFile(suffix=".bencode", delete=False) as temp:
        temp.write(data)
        path = Path(temp.name)
    try:
        for chunk_size in chunk_sizes:
            counters["valid_chunk_runs"] += 1
            return_code, payload, stderr = run_cli(path, chunk_size)
            if return_code != 0 or not payload.get("ok"):
                failures.append(
                    f"valid sample chunk={chunk_size} failed rc={return_code} "
                    f"error={payload.get('error')} stderr={stderr}"
                )
                continue
            actual = normalize_cpp_node(payload["root"])
            if actual != expected:
                failures.append(
                    f"tree/range mismatch chunk={chunk_size} data={data[:120]!r}\n"
                    f"expected={expected!r}\nactual={actual!r}"
                )
            cpp_duplicates = [
                (
                    base64.b64decode(item["key_b64"]),
                    [item["key_range"]["begin"], item["key_range"]["end"]],
                    item["entry_index"],
                )
                for item in payload.get("duplicate_keys", [])
            ]
            if cpp_duplicates != expected_duplicates:
                failures.append(
                    f"duplicate metadata mismatch chunk={chunk_size}: "
                    f"expected={expected_duplicates!r} actual={cpp_duplicates!r}"
                )
    finally:
        path.unlink(missing_ok=True)


def check_error_sample(data: bytes, chunk_sizes: list[int], failures: list[str], counters: dict[str, int]):
    reference = ReferenceParser(data)
    try:
        reference.parse()
        expected_error: ReferenceError | None = None
    except ReferenceError as exc:
        expected_error = exc

    with tempfile.NamedTemporaryFile(suffix=".bencode", delete=False) as temp:
        temp.write(data)
        path = Path(temp.name)
    try:
        for chunk_size in chunk_sizes:
            counters["error_chunk_runs"] += 1
            return_code, payload, _stderr = run_cli(path, chunk_size)
            if expected_error is None:
                if return_code != 0 or not payload.get("ok"):
                    failures.append(f"expected valid mutation/sample but CLI failed: {data[:120]!r}")
                continue
            if return_code == 0 or payload.get("ok"):
                failures.append(
                    f"expected {expected_error.code}@{expected_error.offset} but CLI succeeded "
                    f"for {data[:120]!r}"
                )
                continue
            actual_error = payload["error"]
            if actual_error["code"] != expected_error.code or actual_error["offset"] != expected_error.offset:
                failures.append(
                    f"error mismatch chunk={chunk_size} data={data[:160]!r}: "
                    f"expected {expected_error.code}@{expected_error.offset} "
                    f"actual {actual_error['code']}@{actual_error['offset']} "
                    f"message={actual_error.get('message')}"
                )
    finally:
        path.unlink(missing_ok=True)


def run_benchmark_gate(failures: list[str]) -> dict[str, Any]:
    ARTIFACTS.mkdir(exist_ok=True)
    report_path = ARTIFACTS / "benchmark-report.json"
    command = [
        str(BENCH),
        "--rounds=5",
        "--gate-mbps=250",
        f"--output={report_path}",
    ]
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    if completed.returncode != 0:
        failures.append(f"benchmark gate command failed rc={completed.returncode}: {completed.stdout[-1000:]} {completed.stderr[-1000:]}")
    report: dict[str, Any] = {}
    if report_path.exists():
        report = json.loads(report_path.read_text())
        if not report.get("passed"):
            failures.append(f"benchmark report did not pass: {json.dumps(report)[:2000]}")
        memory = report.get("memory", {})
        if memory.get("active_container_bytes", 0) >= 128 * 1024:
            failures.append("active container state exceeds 128 KiB")
        for profile in report.get("profiles", []):
            if profile.get("median_mbps", 0.0) < 250.0:
                failures.append(f"profile {profile.get('name')} median below 250 MB/s")
    else:
        failures.append("benchmark report was not written")
    return report


def main() -> int:
    ARTIFACTS.mkdir(exist_ok=True)
    build = subprocess.run(["make", "-C", str(ROOT), "all"], capture_output=True, text=True, check=False)
    (ARTIFACTS / "acceptance-build.log").write_text(build.stdout + build.stderr)
    if build.returncode != 0:
        print(build.stdout[-4000:])
        print(build.stderr[-4000:], file=sys.stderr)
        return 1

    rng = random.Random(20261211 + 37)
    failures: list[str] = []
    counters = {
        "valid_samples": 0,
        "valid_chunk_runs": 0,
        "error_samples": 0,
        "error_chunk_runs": 0,
    }

    curated_valid = [
        b"i0e",
        b"i-42e",
        b"i-9223372036854775808e",
        b"i9223372036854775807e",
        b"i123456789012345678901234567890e",
        b"0:",
        b"4:\x00\x01\xfe\xff",
        b"li1ei-2e0:3:abce",
        b"d1:ai1e1:b3:abce",
        b"d1:a4:\x00\x01\x02\xff" b"1:ai-42ee",
        b"d2:\x00\x01li0ee1:z4:\xff\x00\x01\x02e",
        b"d1:ad1:bi0ee1:clee",
    ]
    for sample in curated_valid:
        counters["valid_samples"] += 1
        check_valid_sample(sample, [1, 2, 3, 7, 64, 4096], failures, counters)

    random_valid = [generate_value(rng) for _ in range(120)]
    for sample in random_valid:
        counters["valid_samples"] += 1
        check_valid_sample(sample, [1, 3, 17, 256], failures, counters)

    curated_errors = [
        b"",
        b"x",
        b"e",
        b"i",
        b"i-",
        b"i12",
        b"i12x",
        b"i01e",
        b"i-0e",
        b"i-e",
        b"12",
        b"1:",
        b"3:ab",
        b"12x:",
        b"l",
        b"ld",
        b"d1:a",
        b"d1:ae",
        b"di1ee",
        b"li0e",
        b"i0eX",
        b"i0ei1e",
        b"deX",
        b"d1:bi1e1:ai2ee",
        b"d1:\x01i0e1:\x00i1ee",
    ]
    for sample in curated_errors:
        counters["error_samples"] += 1
        check_error_sample(sample, [1, 7, 64], failures, counters)

    truncation_candidates = curated_valid + random_valid
    for _ in range(80):
        source = rng.choice(truncation_candidates)
        cut = rng.randrange(0, len(source) + 1)
        sample = source[:cut]
        counters["error_samples"] += 1
        check_error_sample(sample, [1, rng.choice([2, 5, 13, 128])], failures, counters)

    mutation_candidates = curated_valid + random_valid[:60]
    for _ in range(60):
        source = bytearray(rng.choice(mutation_candidates))
        if not source:
            source.extend(b"i0e")
        mode = rng.randrange(3)
        position = rng.randrange(len(source))
        if mode == 0:
            source[position] = rng.randrange(256)
        elif mode == 1:
            source.insert(position, rng.randrange(256))
        else:
            del source[position]
        counters["error_samples"] += 1
        check_error_sample(bytes(source), [1, 11], failures, counters)

    benchmark_report = run_benchmark_gate(failures)

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "passed": not failures,
        "counters": counters,
        "failure_count": len(failures),
        "failures": failures[:50],
        "benchmark": benchmark_report,
    }
    (ARTIFACTS / "acceptance-report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    (ARTIFACTS / "acceptance-summary.txt").write_text(
        f"passed={report['passed']} failures={len(failures)}\n"
        f"valid_samples={counters['valid_samples']} valid_chunk_runs={counters['valid_chunk_runs']}\n"
        f"error_samples={counters['error_samples']} error_chunk_runs={counters['error_chunk_runs']}\n"
    )
    print(json.dumps(report["counters"], indent=2))
    if benchmark_report:
        for profile in benchmark_report.get("profiles", []):
            print(
                f"benchmark {profile['name']}: median={profile.get('median_mbps'):.3f} MB/s "
                f"passed={profile.get('gate_passed')}"
            )
        memory = benchmark_report.get("memory", {})
        print(f"active container state={memory.get('active_container_bytes')} bytes")
    if failures:
        print(f"ACCEPTANCE FAILED: {len(failures)} failures", file=sys.stderr)
        for failure in failures[:20]:
            print(f"- {failure}", file=sys.stderr)
        return 1
    print("ACCEPTANCE PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
