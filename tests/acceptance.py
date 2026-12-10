#!/usr/bin/env python3
"""End-to-end acceptance and chunk-equivalence checks for ubbp."""

from __future__ import annotations

import json
import random
import subprocess
import sys
import time
from pathlib import Path

from reference_model import assert_matches_reference, BRACKET_PAIRS

ROOT = Path(__file__).resolve().parent.parent
CLI = ROOT / "build" / "ubbp"
CHUNK_SIZES = [1, 2, 3, 5, 7, 13, 31, 64, 128, 4096]


def run_cli(data: bytes, chunk_size: int | None = None) -> tuple[dict, int, str]:
    command = [str(CLI), "parse", "--file", "-"]
    if chunk_size is not None:
        command.extend(["--chunk-size", str(chunk_size)])
    completed = subprocess.run(
        command,
        input=data,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    try:
        report = json.loads(completed.stdout.decode("utf-8"))
    except json.JSONDecodeError as exc:
        raise AssertionError(
            f"CLI did not return JSON for chunk={chunk_size}: {exc}\n"
            f"stdout={completed.stdout[:1000]!r}\nstderr={completed.stderr.decode()[:1000]}"
        ) from exc
    return report, completed.returncode, completed.stderr.decode("utf-8", "replace")


def check_text_case(label: str, text: str) -> dict:
    data = text.encode("utf-8")
    whole, whole_code, _ = run_cli(data, 1024 * 1024 * 1024)
    for chunk_size in CHUNK_SIZES:
        chunked, code, stderr = run_cli(data, chunk_size)
        if chunked != whole:
            raise AssertionError(
                f"{label}: chunk {chunk_size} report differs from whole\n"
                f"whole={json.dumps(whole, ensure_ascii=False, sort_keys=True)}\n"
                f"chunk={json.dumps(chunked, ensure_ascii=False, sort_keys=True)}\n"
                f"stderr={stderr}"
            )
        if code != whole_code:
            raise AssertionError(
                f"{label}: chunk {chunk_size} exit code {code} != whole {whole_code}"
            )
    assert_matches_reference(text, whole)
    print(f"ok text case {label}: {len(data)} bytes, {whole['counts']['pairs']} pairs")
    return whole


def check_bytes_parity(label: str, data: bytes, expected_error: str | None = None) -> None:
    whole, code, _ = run_cli(data, 1024 * 1024 * 1024)
    if expected_error is not None:
        assert whole["error"] is not None, (label, whole)
        assert whole["error"]["code"] == expected_error, (label, whole["error"])
        assert code == 2, (label, code)
    for chunk_size in CHUNK_SIZES:
        chunked, _code, _stderr = run_cli(data, chunk_size)
        assert chunked == whole, f"{label}: chunk {chunk_size} differs"
    print(f"ok byte case {label}: {len(data)} bytes")


def curated_cases() -> list[tuple[str, str]]:
    unicode_brackets = " ".join(
        f"{chr(opening)}{chr(closing)}" for opening, closing, _kind, _name in BRACKET_PAIRS
    )
    return [
        ("basic", "a(b)c"),
        ("nested", "x([{【〔】}])y"),
        ("unicode-table", unicode_brackets),
        ("cjk-direction", "中文（括号【x】）\u202Bbidi\u202Cend"),
        ("bidi-restore", "a\u202Eabc\u202Cdef"),
        ("isolate-restore", "a\u2067שלום\u2069b\u2066EN\u2069c"),
        ("fsi-first-rtl", "\u2068ש\u2069"),
        ("fsi-first-ltr", "\u2068ABC\u2069"),
        ("orphans", "(] \u202C"),
        ("mixed-orphans", ") ( [ \u202Bx\u202C \u2069"),
        ("deep-control", "\u202A\u202B\u202D\u202Etext\u202C\u202C\u202C\u202C"),
        ("empty", ""),
    ]


def random_cases(count: int = 250) -> None:
    rng = random.Random(50023)
    brackets = [cp for pair in BRACKET_PAIRS for cp in pair[:2]]
    controls = [0x202A, 0x202B, 0x202C, 0x202D, 0x202E, 0x2066, 0x2067, 0x2068, 0x2069]
    letters = ["a", "z", "0", " ", "中", "文", "括", "号", "ا", "ب", "ש", "ל"]
    for case_index in range(count):
        code_points: list[int] = []
        for _ in range(rng.randrange(0, 180)):
            choice = rng.randrange(100)
            if choice < 38:
                code_points.append(rng.choice(brackets))
            elif choice < 53:
                code_points.append(rng.choice(controls))
            else:
                code_points.append(ord(rng.choice(letters)))
        text = "".join(chr(cp) for cp in code_points)
        check_text_case(f"random-{case_index}", text)


def invalid_byte_cases() -> None:
    check_bytes_parity("invalid-leading-byte", b"\xffa", "invalid_utf8")
    check_bytes_parity("invalid-continuation", b"\xc0A", "invalid_utf8")
    check_bytes_parity("surrogate-like", b"\xed\xa0\x80", "invalid_utf8")
    check_bytes_parity("truncated-cjk-tail", "a（".encode() + b"\xe4\xb8", "truncated_utf8")
    check_bytes_parity("truncated-three-byte", "中文".encode()[:5], "truncated_utf8")
    check_bytes_parity("truncated-four-byte", "😀".encode()[:3], "truncated_utf8")


def main() -> int:
    if not CLI.exists():
        print(f"missing {CLI}; run make first", file=sys.stderr)
        return 1
    curated = curated_cases()
    for label, text in curated_cases():
        check_text_case(label, text)
    random_cases()
    invalid_byte_cases()
    artifacts = ROOT / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    report = {
        "schema": "ubbp-acceptance/1",
        "passed": True,
        "generated_at_unix": int(time.time()),
        "curated_text_cases": len(curated),
        "random_text_cases": 250,
        "chunk_sizes": CHUNK_SIZES,
        "reference_model": "tests/reference_model.py",
        "checks": [
            "whole-vs-chunked canonical JSON equality",
            "independent Python stack reference for pairs, orphans, controls and diagnostics",
            "invalid and truncated UTF-8 parity",
        ],
    }
    (artifacts / "acceptance-report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("python acceptance passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
