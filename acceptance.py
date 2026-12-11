#!/usr/bin/env python3
"""End-to-end acceptance checks for the streaming Parquet page scanner.

The checker uses only the Python standard library. It builds the Go scanner,
generates a deterministic Parquet-layout fixture with the project's own writer,
compares every offset against the generation manifest, and exercises corrupted
statistics, wrong footer offsets, truncated headers, and the 400 MiB/s gate.
"""

from __future__ import annotations

import base64
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
BUILD_DIR = ARTIFACTS / "bin"
CHECK_DIR = ARTIFACTS / "acceptance"
FIXTURE_DIR = CHECK_DIR / "fixtures"
LOG_DIR = CHECK_DIR / "logs"
for directory in (BUILD_DIR, CHECK_DIR, FIXTURE_DIR, LOG_DIR):
    directory.mkdir(parents=True, exist_ok=True)

PAGESCAN = BUILD_DIR / "pagescan"
MKPARQUET = BUILD_DIR / "mkparquet"
FIXTURE = FIXTURE_DIR / "rich.parquet"
MANIFEST = FIXTURE_DIR / "rich-manifest.json"
CORRUPT_STATS = FIXTURE_DIR / "corrupt-statistics.parquet"
BAD_OFFSET = FIXTURE_DIR / "wrong-data-offset.parquet"
TRUNCATED_STREAM = FIXTURE_DIR / "truncated-second-header.raw"
REPORT_PATH = ARTIFACTS / "acceptance-report.json"

CHECKS: list[dict[str, object]] = []


def find_tool(name: str, fallback: str) -> str:
    found = shutil.which(name)
    if found:
        return found
    candidate = Path(fallback)
    if candidate.exists():
        return str(candidate)
    return name


GO = find_tool("go", "/home/hj/.local/bin/go")
GOFMT = find_tool("gofmt", "/home/hj/.local/bin/gofmt")


def record(name: str, passed: bool, detail: str = "", **extra: object) -> bool:
    check = {"name": name, "passed": bool(passed), "detail": detail[:4000]}
    check.update(extra)
    CHECKS.append(check)
    print(f"[{'PASS' if passed else 'FAIL'}] {name}: {detail}")
    return bool(passed)


def run(command: list[str], *, timeout: int = 300, check: bool = True) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PATH"] = "/home/hj/.local/bin:" + env.get("PATH", "")
    process = subprocess.run(
        command,
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=timeout,
        check=False,
    )
    if check and process.returncode != 0:
        raise RuntimeError(
            f"command failed ({process.returncode}): {' '.join(command)}\n"
            f"STDOUT:\n{process.stdout[-4000:]}\nSTDERR:\n{process.stderr[-4000:]}"
        )
    return process


def write_log(name: str, process: subprocess.CompletedProcess[str]) -> None:
    (LOG_DIR / name).write_text(
        f"$ {' '.join(process.args if isinstance(process.args, list) else [str(process.args)])}\n\n"
        f"EXIT: {process.returncode}\n\nSTDOUT:\n{process.stdout}\n\nSTDERR:\n{process.stderr}\n",
        encoding="utf-8",
    )


def load_json_stdout(process: subprocess.CompletedProcess[str], label: str) -> dict:
    try:
        value = json.loads(process.stdout)
    except json.JSONDecodeError as error:
        raise RuntimeError(f"{label} did not emit JSON: {error}\n{process.stdout[:2000]}\n{process.stderr[:2000]}") from error
    if not isinstance(value, dict):
        raise RuntimeError(f"{label} emitted non-object JSON")
    return value


def main() -> int:
    go_version = run([GO, "version"]).stdout.strip()
    record("go_version", True, go_version, version=go_version)

    gofmt = run([GOFMT, "-l", "cmd", "internal"], check=False)
    write_log("gofmt.log", gofmt)
    record("gofmt_clean", gofmt.returncode == 0 and not gofmt.stdout.strip(),
           gofmt.stdout.strip() or "all Go files are formatted")

    vet = run([GO, "vet", "./..."], timeout=300, check=False)
    write_log("go-vet.log", vet)
    record("go_vet", vet.returncode == 0, vet.stderr.strip() or "go vet passed")

    tests = run([GO, "test", "-count=1", "./..."], timeout=300, check=False)
    write_log("go-test.log", tests)
    record("go_tests", tests.returncode == 0,
           "all package tests passed" if tests.returncode == 0 else tests.stderr[-2000:])

    build_pagescan = run([GO, "build", "-o", str(PAGESCAN), "./cmd/pagescan"], timeout=300, check=False)
    write_log("build-pagescan.log", build_pagescan)
    record("build_pagescan", build_pagescan.returncode == 0, PAGESCAN.name)

    build_mkparquet = run([GO, "build", "-o", str(MKPARQUET), "./cmd/mkparquet"], timeout=300, check=False)
    write_log("build-mkparquet.log", build_mkparquet)
    record("build_mkparquet", build_mkparquet.returncode == 0, MKPARQUET.name)

    generated = run([str(MKPARQUET), "--out", str(FIXTURE), "--manifest", str(MANIFEST)], check=False)
    write_log("mkparquet.log", generated)
    record("generate_fixture", generated.returncode == 0 and FIXTURE.exists(), generated.stdout.strip())
    if generated.returncode != 0:
        return finish(False, None)

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    expected_pages: list[tuple[dict, dict]] = []
    for column in manifest["columns"]:
        for page in column["pages"]:
            expected_pages.append((column, page))

    scan = run([str(PAGESCAN), "scan", str(FIXTURE), "--compact"], check=False)
    write_log("scan-rich.log", scan)
    original = load_json_stdout(scan, "pagescan scan")
    (CHECK_DIR / "rich-scan.json").write_text(json.dumps(original, indent=2), encoding="utf-8")

    offsets_ok = (
        scan.returncode == 0
        and original.get("ok") is True
        and original.get("magic_ok") is True
        and len(original.get("pages", [])) == len(expected_pages)
        and original.get("metrics", {}).get("buffer_bytes", 0) <= 128 * 1024
    )
    mismatch_details: list[str] = []
    if offsets_ok:
        for index, ((column, expected), actual) in enumerate(zip(expected_pages, original["pages"])):
            checks = {
                "offset": expected["offset"],
                "header_length": expected["header_length"],
                "body_offset": expected["body_offset"],
                "body_size": expected["body_size"],
                "end_offset": expected["end_offset"],
                "total_page_size": expected["total_page_size"],
                "type_code": expected["type_code"],
                "encoding_code": expected["encoding_code"],
                "compression_code": column["compression_code"],
            }
            for key, want in checks.items():
                if actual.get(key) != want:
                    mismatch_details.append(f"page {index} {key}: got {actual.get(key)!r}, want {want!r}")
    else:
        mismatch_details.append(
            f"scan rc={scan.returncode}, ok={original.get('ok')}, "
            f"pages={len(original.get('pages', []))}, expected={len(expected_pages)}"
        )
    record("canonical_offsets_and_fields", not mismatch_details,
           "; ".join(mismatch_details[:8]) or f"{len(expected_pages)} pages match manifest",
           page_count=len(expected_pages),
           buffer_bytes=original.get("metrics", {}).get("buffer_bytes"))

    pages = original.get("pages", [])
    field_expectations = []
    if len(pages) == 4:
        field_expectations = [
            pages[0]["type"] == "DICTIONARY_PAGE" and pages[0]["encoding"] == "PLAIN" and pages[0]["compression"] == "UNCOMPRESSED",
            pages[1]["data_version"] == 1 and pages[1]["encoding"] == "RLE_DICTIONARY" and pages[1]["stats_valid"] is True,
            pages[2]["data_version"] == 2 and pages[2]["encoding"] == "DELTA_BINARY_PACKED" and pages[2]["stats_valid"] is True,
            pages[3]["encoding_code"] == 99 and pages[3]["encoding_known"] is False and pages[3]["compression"] == "ZSTD",
        ]
    record("required_header_fields", len(field_expectations) == 4 and all(field_expectations),
           "page type, compact encoding, data version, codec, statistics, and unknown encoding retained")

    jsonl_scan = run([str(PAGESCAN), "scan", "--format", "jsonl", str(FIXTURE)], check=False)
    write_log("scan-jsonl.log", jsonl_scan)
    jsonl_ok = False
    jsonl_detail = "JSONL scan did not emit four pages and a summary"
    if jsonl_scan.returncode == 0:
        try:
            jsonl_lines = [json.loads(line) for line in jsonl_scan.stdout.splitlines() if line.strip()]
        except json.JSONDecodeError:
            jsonl_lines = []
        jsonl_pages = [line for line in jsonl_lines if line.get("type") not in ("summary",)]
        jsonl_summary = next((line for line in jsonl_lines if line.get("type") == "summary"), None)
        jsonl_ok = (
            len(jsonl_pages) == 4
            and [page["index"] for page in jsonl_pages] == [0, 1, 2, 3]
            and jsonl_summary is not None
            and jsonl_summary.get("ok") is True
            and jsonl_summary.get("metrics", {}).get("buffer_bytes", 0) <= 128 * 1024
        )
        jsonl_detail = f"{len(jsonl_pages)} streaming page events plus summary"
    record("jsonl_streaming_events", jsonl_ok, jsonl_detail)

    raw_fixture = FIXTURE.read_bytes()
    stats_page = expected_pages[1][1]
    stats_header = raw_fixture[stats_page["offset"]:stats_page["offset"] + stats_page["header_length"]]
    stats_marker = b"\x18\x01a"
    stats_pos = stats_header.find(stats_marker)
    stats_ok = False
    stats_detail = "stats marker not found"
    if stats_pos >= 0:
        mutated_stats = bytearray(raw_fixture)
        mutated_stats[stats_page["offset"] + stats_pos + 2] = ord("A")
        CORRUPT_STATS.write_bytes(mutated_stats)
        stats_scan = run([str(PAGESCAN), "scan", str(CORRUPT_STATS), "--compact"], check=False)
        write_log("scan-corrupt-stats.log", stats_scan)
        stats_report = load_json_stdout(stats_scan, "corrupt stats scan")
        stats_pages = stats_report.get("pages", [])
        same_offsets = (
            stats_scan.returncode == 0
            and stats_report.get("ok") is True
            and len(stats_pages) == len(pages)
            and all(a["offset"] == b["offset"] and a["body_offset"] == b["body_offset"]
                    and a["end_offset"] == b["end_offset"] for a, b in zip(stats_pages, pages))
        )
        decoded_min = base64.b64decode(stats_pages[1]["statistics"]["min_value"]).decode() if same_offsets else ""
        stats_ok = same_offsets and decoded_min == "A"
        stats_detail = f"offsets unchanged; mutated min_value decoded as {decoded_min!r}"
    record("corrupt_statistics_keeps_body_location", stats_ok, stats_detail)

    footer_offset = int(manifest["footer_offset"])
    footer_length = int(manifest["footer_length"])
    footer = raw_fixture[footer_offset:footer_offset + footer_length]
    wrong_data_seq = bytes.fromhex("26a601")  # field 9 I64 header + zigzag(83)
    footer_pos = footer.find(wrong_data_seq)
    offset_mutation_ok = False
    offset_detail = "footer data-offset encoding not found"
    if footer_pos >= 0:
        mutated_offset = bytearray(raw_fixture)
        mutated_offset[footer_offset + footer_pos + 1] = 0xA8  # zigzag(84), same varint length
        BAD_OFFSET.write_bytes(mutated_offset)
        bad_scan = run([str(PAGESCAN), "scan", str(BAD_OFFSET), "--compact"], check=False)
        write_log("scan-wrong-offset.log", bad_scan)
        bad_report = load_json_stdout(bad_scan, "wrong offset scan")
        errors_text = json.dumps(bad_report.get("errors", []), ensure_ascii=False)
        offset_mutation_ok = (
            bad_scan.returncode != 0
            and bad_report.get("ok") is False
            and len(bad_report.get("pages", [])) == 4
            and "data page offset" in errors_text
        )
        offset_detail = "four pages retained but footer offset mismatch caused failure" if offset_mutation_ok else errors_text[-1000:]
    record("same_page_count_wrong_offset_fails", offset_mutation_ok, offset_detail)

    first_column = manifest["columns"][0]
    region_start = int(first_column["start_offset"])
    region_length = int(first_column["total_compressed_size"])
    region = raw_fixture[region_start:region_start + region_length]
    first_page_end_relative = int(first_column["pages"][0]["end_offset"]) - region_start
    second_header_half = int(first_column["pages"][1]["header_length"]) // 2
    truncated = region[:first_page_end_relative + second_header_half]
    TRUNCATED_STREAM.write_bytes(truncated)
    trunc_scan = run([str(PAGESCAN), "stream", str(TRUNCATED_STREAM), "--codec", "0", "--compact"], check=False)
    write_log("stream-truncated.log", trunc_scan)
    trunc_report = load_json_stdout(trunc_scan, "truncated stream")
    trunc_pages = trunc_report.get("pages", [])
    trunc_ok = (
        trunc_scan.returncode != 0
        and len(trunc_pages) == 1
        and trunc_pages[0]["offset"] == 0
        and trunc_pages[0]["end_offset"] == first_page_end_relative
        and bool(trunc_report.get("errors"))
    )
    record("truncated_header_preserves_previous_page", trunc_ok,
           f"scanned {len(trunc_pages)} complete page(s), prior end={first_page_end_relative}")

    benchmark = run([
        str(PAGESCAN), "bench",
        "--bytes-mb", "64",
        "--page-kb", "64",
        "--gate-mib-s", "400",
    ], timeout=300, check=False)
    write_log("benchmark.log", benchmark)
    benchmark_data: dict[str, object] = {}
    benchmark_ok = False
    benchmark_detail = benchmark.stderr[-1000:] or "benchmark did not produce JSON"
    if benchmark.returncode == 0:
        benchmark_data = load_json_stdout(benchmark, "pagescan bench")
        throughput = float(benchmark_data.get("mib_per_second", 0.0))
        buffer_bytes = int(benchmark_data.get("buffer_bytes", 0))
        benchmark_ok = throughput >= 400.0 and buffer_bytes <= 128 * 1024 and bool(benchmark_data.get("gate_passed"))
        benchmark_detail = f"{throughput:.1f} MiB/s with {buffer_bytes} bytes fixed buffer"
    record("performance_and_memory_budget", benchmark_ok, benchmark_detail, benchmark=benchmark_data)
    (ARTIFACTS / "benchmark-report.json").write_text(
        json.dumps(benchmark_data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return finish(all(check["passed"] for check in CHECKS), benchmark_data)


def finish(passed: bool, benchmark: dict[str, object] | None) -> int:
    report = {
        "passed": passed,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "checks": CHECKS,
        "benchmark": benchmark or {},
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (CHECK_DIR / "acceptance-report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    passed_count = sum(1 for check in CHECKS if check["passed"])
    print(f"\nAcceptance: {passed_count}/{len(CHECKS)} checks passed -> {REPORT_PATH}")
    return 0 if passed else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        report = {
            "passed": False,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "checks": CHECKS,
            "fatal_error": str(error),
        }
        REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Acceptance fatal error: {error}", file=sys.stderr)
        raise SystemExit(1)
