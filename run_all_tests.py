#!/usr/bin/env python3
"""One-command acceptance for the zfn Zstandard frame navigator.

The script uses only the Python standard library plus the local C toolchain.
It builds the C library/CLI/benchmark, runs the C regression suite, builds and
runs an ASan/UBSan binary, checks CLI chunk independence on generated and real
Zstandard fixtures, and enforces the 400 MB/s / 128 KiB gates.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
BUILD = ROOT / "build"
GENERATED = ROOT / "tests" / "fixtures" / "streams"
REAL = ROOT / "tests" / "fixtures" / "real"

CHUNK_MATRIX = [1, 2, 3, 7, 13, 64, 127, 257, 1024, 4096, 65536]
CLI_MATRIX = [1, 2, 3, 7, 64, 257, 4096, 65536]


def run(command: list[str], log_name: str | None = None,
        env: dict[str, str] | None = None, check: bool = True) -> subprocess.CompletedProcess[str]:
    print(f"$ {' '.join(command)}")
    started = time.monotonic()
    completed = subprocess.run(
        command, cwd=ROOT, text=True, capture_output=True, env=env,
    )
    elapsed = time.monotonic() - started
    output = completed.stdout + ("\n" + completed.stderr if completed.stderr else "")
    if log_name:
        (ARTIFACTS / log_name).write_text(output, encoding="utf-8")
    print(f"  exit={completed.returncode} in {elapsed:.2f}s")
    if completed.returncode != 0:
        tail = "\n".join(output.splitlines()[-80:])
        print(tail)
        if check:
            raise SystemExit(f"command failed: {' '.join(command)}")
    return completed


def parse_jsonl(stdout: str) -> list[dict]:
    records = []
    for line in stdout.splitlines():
        line = line.strip()
        if line:
            records.append(json.loads(line))
    return records


def canonical_records(records: list[dict]) -> list[dict]:
    return [record for record in records if record.get("type") != "summary"]


def check_cli_file(path: Path, expected_exit: int | None = None) -> int:
    baseline: str | None = None
    summary: dict | None = None
    for chunk_size in CLI_MATRIX:
        completed = run([
            str(BUILD / "zfn"), "--json", "--chunk-size", str(chunk_size), str(path),
        ], log_name=None, check=False)
        if expected_exit is not None and completed.returncode != expected_exit:
            raise SystemExit(
                f"{path.name} chunk={chunk_size}: exit {completed.returncode}, "
                f"expected {expected_exit}\n{completed.stderr}"
            )
        if expected_exit is None and completed.returncode not in (0, 3):
            raise SystemExit(f"{path.name} chunk={chunk_size}: unexpected exit {completed.returncode}")
        records = parse_jsonl(completed.stdout)
        summaries = [record for record in records if record.get("type") == "summary"]
        if len(summaries) != 1:
            raise SystemExit(f"{path.name} chunk={chunk_size}: expected one summary")
        summary = summaries[0]
        canonical = json.dumps(canonical_records(records), sort_keys=True, separators=(",", ":"))
        if baseline is None:
            baseline = canonical
        elif canonical != baseline:
            raise SystemExit(f"{path.name}: chunk independence mismatch at chunk={chunk_size}")
    assert summary is not None
    return int(summary["frame_count"])


def main() -> int:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    BUILD.mkdir(parents=True, exist_ok=True)
    summary: dict[str, object] = {"stages": {}}
    overall_started = time.monotonic()

    print("== 1/6 generate deterministic fault fixtures ==")
    run([sys.executable, str(ROOT / "tools" / "generate_fixtures.py"),
         "--out", str(GENERATED)], log_name="fixture-generation.log")
    manifest_path = GENERATED / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    print("== 2/6 build C library, CLI, tests and benchmark ==")
    run(["make", "all"], log_name="build.log")
    if not (BUILD / "zfn").is_file() or not (BUILD / "test_zfn").is_file():
        raise SystemExit("build outputs missing")
    summary["stages"]["build"] = "ok"

    print("== 3/6 C regression suite ==")
    test_run = run([str(BUILD / "test_zfn")], log_name="test.log")
    match = re.search(r"ZFN_TEST_SUMMARY checks=(\d+) failures=(\d+)", test_run.stdout)
    if not match or int(match.group(2)) != 0:
        raise SystemExit("C regression suite failed or summary missing")
    check_count = int(match.group(1))
    summary["stages"]["c_tests"] = {"checks": check_count, "failures": 0}
    print(f"  C checks passed: {check_count}")

    print("== 4/6 ASan + UBSan regression ==")
    cc = os.environ.get("CC", "cc")
    asan_binary = BUILD / "test_zfn_asan_static"
    run([
        cc, "-std=c11", "-g", "-O1", "-Wall", "-Wextra", "-Wpedantic", "-Wshadow",
        "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
        "-static-libasan", "-static-libubsan",
        "-Iinclude", str(ROOT / "tests" / "test_zfn.c"),
        str(ROOT / "src" / "zfn.c"), "-o", str(asan_binary),
    ], log_name="asan-build.log")
    asan_run = run([str(asan_binary)], log_name="asan.log", env={
        **os.environ,
        "ASAN_OPTIONS": "detect_leaks=1:abort_on_error=1",
        "UBSAN_OPTIONS": "print_stacktrace=1:halt_on_error=1",
    })
    asan_match = re.search(r"ZFN_TEST_SUMMARY checks=(\d+) failures=(\d+)", asan_run.stdout)
    if not asan_match or int(asan_match.group(2)) != 0:
        raise SystemExit("ASan/UBSan regression failed")
    summary["stages"]["asan_ubsan"] = {"checks": int(asan_match.group(1)), "failures": 0}

    print("== 5/6 CLI chunk equivalence and recovery matrix ==")
    cli_file_count = 0
    for name, expectation in sorted(manifest.items()):
        if name == "manifest.json":
            continue
        path = GENERATED / name
        if not path.is_file():
            raise SystemExit(f"generated fixture missing: {path}")
        expected_exit = int(expectation.get("expect_exit", 0))
        check_cli_file(path, expected_exit=expected_exit)
        cli_file_count += 1
        print(f"  OK generated {name} (expected exit {expected_exit})")

    real_count = 0
    if REAL.is_dir():
        for path in sorted(REAL.glob("*.zst")):
            check_cli_file(path, expected_exit=0)
            real_count += 1
            print(f"  OK real zstd {path.name}")
    summary["stages"]["cli_matrix"] = {
        "generated_files": cli_file_count,
        "real_files": real_count,
        "chunk_sizes": CLI_MATRIX,
    }

    print("== 6/6 throughput and resident-state gates ==")
    bench_run = run([
        str(BUILD / "bench_zfn"), "--bytes", str(128 * 1024 * 1024),
        "--chunk-size", "65536", "--runs", "3",
        "--report", str(ARTIFACTS / "benchmark-report.json"),
    ], log_name="benchmark.log")
    report = json.loads((ARTIFACTS / "benchmark-report.json").read_text())
    if not report.get("passed"):
        raise SystemExit(f"performance/resource gate failed: {report}")
    if report["best_mbps_decimal"] < 400.0:
        raise SystemExit(f"throughput below 400 MB/s: {report['best_mbps_decimal']}")
    if report["navigator_state_bytes"] >= 128 * 1024:
        raise SystemExit("navigator state exceeds 128 KiB")
    summary["stages"]["benchmark"] = {
        "best_mbps_decimal": report["best_mbps_decimal"],
        "mean_mbps_decimal": report["mean_mbps_decimal"],
        "navigator_state_bytes": report["navigator_state_bytes"],
        "bytes": report["bytes"],
        "passed": True,
    }
    print(f"  best {report['best_mbps_decimal']:.2f} MB/s; "
          f"state {report['navigator_state_bytes']} bytes")

    summary["elapsed_seconds"] = round(time.monotonic() - overall_started, 3)
    summary["result"] = "passed"
    (ARTIFACTS / "run-summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print("\nALL ACCEPTANCE STAGES PASSED")
    print(f"report: {ARTIFACTS / 'run-summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
