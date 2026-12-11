#!/usr/bin/env python3
"""End-to-end acceptance gate for the machoslice Go parser."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
BIN = ROOT / "bin" / "machoslice"
BENCH_SIZE = 256 * 1024 * 1024


def find_go() -> str:
    go = os.environ.get("GO")
    if go and Path(go).exists():
        return go
    found = shutil.which("go")
    if found:
        return found
    for candidate in (
        "/home/hj/.local/bin/go",
        "/home/hj/go/bin/go",
        "/usr/local/go/bin/go",
    ):
        if Path(candidate).exists():
            return candidate
    raise RuntimeError("Go toolchain was not found")


def run_command(command: list[str], *, capture: bool = False) -> subprocess.CompletedProcess[str]:
    print("+", " ".join(command), flush=True)
    return subprocess.run(
        command,
        cwd=ROOT,
        check=True,
        text=True,
        capture_output=capture,
    )


def pack_fat(entries: list[tuple[int, int, int, int, int]], total_size: int, bits: int = 32) -> bytes:
    """Pack a deterministic big-endian fat or fat64 container."""
    import struct

    entry_size = 20 if bits == 32 else 32
    magic = 0xCAFEBABE if bits == 32 else 0xCAFEBABF
    data = bytearray(total_size)
    struct.pack_into(">I", data, 0, magic)
    struct.pack_into(">I", data, 4, len(entries))
    for index, entry in enumerate(entries):
        cpu_type, cpu_subtype, offset, size, alignment = entry[:5]
        record_offset = 8 + index * entry_size
        if bits == 32:
            struct.pack_into(
                ">IIIII",
                data,
                record_offset,
                cpu_type,
                cpu_subtype,
                offset,
                size,
                alignment,
            )
        else:
            reserved = entry[5] if len(entry) > 5 else 0
            struct.pack_into(
                ">IIQQII",
                data,
                record_offset,
                cpu_type,
                cpu_subtype,
                offset,
                size,
                alignment,
                reserved,
            )
    return bytes(data)


def cli_parse(path: Path, chunk_size: int) -> dict[str, Any]:
    result = subprocess.run(
        [str(BIN), "parse", "--chunk-size", str(chunk_size), "--format", "json", str(path)],
        cwd=ROOT,
        check=True,
        text=True,
        capture_output=True,
    )
    return json.loads(result.stdout)


CHECKS: list[dict[str, Any]] = []


def record(name: str, category: str, function):
    started = time.perf_counter()
    try:
        metrics = function() or {}
        check = {
            "name": name,
            "category": category,
            "passed": True,
            "duration_seconds": round(time.perf_counter() - started, 6),
            "metrics": metrics,
            "error": None,
        }
        print(f"PASS {name} ({check['duration_seconds']:.3f}s)")
    except Exception as exc:  # noqa: BLE001 - collect every acceptance failure
        check = {
            "name": name,
            "category": category,
            "passed": False,
            "duration_seconds": round(time.perf_counter() - started, 6),
            "metrics": {},
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }
        print(f"FAIL {name}: {check['error']}")
    CHECKS.append(check)
    return check


def check_go_tests(go_bin: str) -> dict[str, Any]:
    run_command([go_bin, "test", "-count=1", "./..."])
    run_command([go_bin, "vet", "./..."])
    return {"command": "go test ./... && go vet ./..."}


def check_build(go_bin: str) -> dict[str, Any]:
    BIN.parent.mkdir(parents=True, exist_ok=True)
    run_command([go_bin, "build", "-o", str(BIN), "./cmd/machoslice"])
    return {"binary": str(BIN.relative_to(ROOT)), "bytes": BIN.stat().st_size}


def check_benchmark() -> dict[str, Any]:
    report_path = ARTIFACTS / "benchmark-report.json"
    run_command([
        str(BIN),
        "bench",
        "--size",
        str(BENCH_SIZE),
        "--chunk-size",
        "65536",
        "--runs",
        "5",
        "--output",
        str(report_path),
    ])
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if not report["passed_throughput"]:
        raise AssertionError(f"throughput gate failed: {report['best_throughput_mb_per_s']} MB/s")
    if not report["passed_resource"] or report["max_parser_state_bytes"] > 256 * 1024:
        raise AssertionError(
            f"resource gate failed: {report['max_parser_state_bytes']} bytes"
        )
    return {
        "size_bytes": report["size_bytes"],
        "best_mb_per_s": round(report["best_throughput_mb_per_s"], 2),
        "median_mb_per_s": round(report["median_throughput_mb_per_s"], 2),
        "max_parser_state_bytes": report["max_parser_state_bytes"],
        "scratch_bytes": report["scratch_bytes"],
        "passed": report["passed"],
    }


def check_overlap_and_chunk_equivalence() -> dict[str, Any]:
    entries = [
        (7, 3, 256, 512, 2),
        (0x01000007, 0x80000003, 512, 512, 3),
        (0x0100000C, 0, 1024, 256, 4),
        (0xDEADBEEF, 0x12345678, 0, 128, 0),
        (12, 0, 700, 100, 2),
    ]
    data = pack_fat(entries, 4096)
    with tempfile.TemporaryDirectory(prefix="machoslice-accept-") as directory:
        path = Path(directory) / "overlap.macho"
        path.write_bytes(data)
        one_byte = cli_parse(path, 1)
        large_chunks = cli_parse(path, 65536)
        if one_byte != large_chunks:
            raise AssertionError("CLI chunk-size 1 and 65536 reports differ")

    if one_byte["architecture_order"] != [
        "i386",
        "x86_64",
        "arm64",
        "unknown_0xdeadbeef",
        "arm",
    ]:
        raise AssertionError(f"architecture order mismatch: {one_byte['architecture_order']}")
    ranges = [(s["offset"], s["end"]) for s in one_byte["slices"]]
    if ranges != [(256, 768), (512, 1024), (1024, 1280), (0, 128), (700, 800)]:
        raise AssertionError(f"slice endpoints mismatch: {ranges}")
    overlap_pairs = [(o["a"], o["b"], o["start"], o["end"], o["bytes"], o["relation"]) for o in one_byte["overlaps"]]
    expected_overlaps = [
        (0, 1, 512, 768, 256, "partial_overlap"),
        (0, 4, 700, 768, 68, "partial_overlap"),
        (1, 4, 700, 800, 100, "contains"),
    ]
    if overlap_pairs != expected_overlaps:
        raise AssertionError(f"overlap relationships mismatch: {overlap_pairs}")
    unknown = one_byte["slices"][3]
    if unknown["status"] != "unknown_architecture" or not unknown["in_bounds"]:
        raise AssertionError(f"unknown architecture blocked slice: {unknown}")
    if one_byte.get("first_error") is not None:
        raise AssertionError(f"valid overlap fixture reported error: {one_byte['first_error']}")
    return {"slices": len(ranges), "overlap_pairs": len(overlap_pairs), "chunk_modes": [1, 65536]}


def check_truncated_table_offset() -> dict[str, Any]:
    full = pack_fat(
        [(7, 3, 0, 0, 0), (12, 0, 0, 0, 0), (0x0100000C, 0, 0, 0, 0)],
        128,
    )
    truncated = full[: 8 + 2 * 20 + 7]
    with tempfile.TemporaryDirectory(prefix="machoslice-trunc-") as directory:
        path = Path(directory) / "truncated.macho"
        path.write_bytes(truncated)
        report = cli_parse(path, 1)
    first = report["first_error"]
    if not first or first["code"] != "truncated_fat_arch":
        raise AssertionError(f"unexpected first error: {first}")
    if first["offset"] != len(truncated) or first["structure_offset"] != 48:
        raise AssertionError(f"error offsets mismatch: {first}")
    if len(report["slices"]) != 2:
        raise AssertionError(f"confirmed slices={len(report['slices'])} want 2")
    return {"input_bytes": len(truncated), "error_offset": first["offset"], "confirmed_slices": 2}


def check_invalid_magic_strict_cli() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="machoslice-bad-") as directory:
        path = Path(directory) / "bad.macho"
        path.write_bytes(b"not a Mach-O file")
        default = subprocess.run(
            [str(BIN), "parse", "--chunk-size", "1", str(path)],
            cwd=ROOT,
            text=True,
            capture_output=True,
            check=True,
        )
        report = json.loads(default.stdout)
        strict = subprocess.run(
            [str(BIN), "parse", "--strict", str(path)],
            cwd=ROOT,
            text=True,
            capture_output=True,
        )
    if report["first_error"]["code"] != "invalid_magic" or report["first_error"]["offset"] != 0:
        raise AssertionError(f"invalid magic report mismatch: {report['first_error']}")
    if strict.returncode != 1:
        raise AssertionError(f"strict CLI exit={strict.returncode} want 1")
    return {"default_exit": 0, "strict_exit": strict.returncode, "error_offset": 0}


def check_real_fixture() -> dict[str, Any]:
    path = ROOT / "testdata" / "fat-gcc-386-amd64-darwin-exec.macho"
    if not path.exists():
        raise FileNotFoundError(path)
    report = cli_parse(path, 1)
    if report.get("first_error") is not None:
        raise AssertionError(f"real fixture error: {report['first_error']}")
    expected = [
        ("i386", 4096, 16684, 12588),
        ("x86_64", 20480, 28992, 8512),
    ]
    actual = [
        (s["name"], s["offset"], s["end"], s["size"])
        for s in report["slices"]
    ]
    if actual != expected:
        raise AssertionError(f"real fixture ranges mismatch: {actual} != {expected}")
    return {"fixture": str(path.relative_to(ROOT)), "slices": actual}


def main() -> int:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    go_bin = find_go()

    record("go_unit_tests_and_vet", "correctness", lambda: check_go_tests(go_bin))
    record("build_cli", "build", lambda: check_build(go_bin))
    if CHECKS[-1]["passed"]:
        record("benchmark_256mib_gate", "performance-resource", check_benchmark)
        record("cli_overlap_zero_unknown_chunk_equivalence", "correctness", check_overlap_and_chunk_equivalence)
        record("truncated_table_first_error_offset", "error-offset", check_truncated_table_offset)
        record("invalid_magic_and_strict_exit", "error-handling", check_invalid_magic_strict_cli)
        record("real_universal_macho_fixture", "compatibility", check_real_fixture)

    passed = sum(1 for check in CHECKS if check["passed"])
    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "tool": "acceptance.py",
        "passed": passed == len(CHECKS),
        "passed_checks": passed,
        "total_checks": len(CHECKS),
        "checks": CHECKS,
    }
    output = ARTIFACTS / "acceptance-report.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nAcceptance summary: {passed}/{len(CHECKS)} checks passed")
    print(f"Report written to {output}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
