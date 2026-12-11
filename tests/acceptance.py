#!/usr/bin/env python3
"""End-to-end acceptance checks for the flacmeta C parser and CLI."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"
CLI = BUILD / "flacmeta"
C_TESTS = BUILD / "flacmeta_tests"
ARTIFACTS = ROOT / "artifacts"


def u32be(value: int) -> bytes:
    return value.to_bytes(4, "big")


def u32le(value: int) -> bytes:
    return value.to_bytes(4, "little")


def block_header(block_type: int, last: bool, length: int) -> bytes:
    return bytes([(0x80 if last else 0x00) | (block_type & 0x7F)]) + length.to_bytes(
        3, "big"
    )


def block(block_type: int, last: bool, body: bytes) -> bytes:
    return block_header(block_type, last, len(body)) + body


def streaminfo_body() -> bytes:
    body = bytearray(34)
    body[0:2] = (4096).to_bytes(2, "big")
    body[2:4] = (4096).to_bytes(2, "big")
    body[4:7] = (1234).to_bytes(3, "big")
    body[7:10] = (5678).to_bytes(3, "big")
    packed = (
        (44100 << 44)
        | ((2 - 1) << 41)
        | ((16 - 1) << 36)
        | 123456789
    )
    body[10:18] = packed.to_bytes(8, "big")
    body[18:34] = bytes(range(16))
    return bytes(body)


def vorbis_body(vendor: bytes, comments: list[bytes]) -> bytes:
    result = u32le(len(vendor)) + vendor + u32le(len(comments))
    for comment in comments:
        result += u32le(len(comment)) + comment
    return result


def picture_body(image_length: int = 32) -> bytes:
    mime = b"image/png"
    description = "封面图".encode("utf-8")
    image = bytes((0x40 + i) & 0xFF for i in range(image_length))
    return (
        u32be(3)
        + u32be(len(mime))
        + mime
        + u32be(len(description))
        + description
        + u32be(64)
        + u32be(48)
        + u32be(24)
        + u32be(0)
        + u32be(image_length)
        + image
    )


def build_rich(padding_length: int = 128, unknown_length: int = 37) -> bytes:
    vendor = b"FlacMeta Test"
    comments = [
        "TITLE=测试".encode("utf-8"),
        b"ARTIST=Codex",
        b"EMPTY=",
        b"DESC=multi\nline",
    ]
    return (
        b"fLaC"
        + block(0, False, streaminfo_body())
        + block(100, False, bytes(range(unknown_length)))
        + block(1, False, b"\0" * padding_length)
        + block(4, False, vorbis_body(vendor, comments))
        + block(6, True, picture_body())
    )


def reference_parse(data: bytes) -> dict[str, Any]:
    if data[:4] != b"fLaC":
        raise ValueError("bad magic")
    position = 4
    blocks: list[dict[str, Any]] = []

    while True:
        header_offset = position
        flags = data[position]
        block_type = flags & 0x7F
        last = bool(flags & 0x80)
        length = int.from_bytes(data[position + 1 : position + 4], "big")
        body_offset = position + 4
        end_offset = body_offset + length
        if end_offset > len(data):
            raise ValueError("block extends beyond input")

        record: dict[str, Any] = {
            "index": len(blocks),
            "type": block_type,
            "last": last,
            "length": length,
            "header_offset": header_offset,
            "body_offset": body_offset,
            "end_offset": end_offset,
        }
        cursor = body_offset
        body = data[body_offset:end_offset]

        if block_type == 0:
            if length != 34:
                raise ValueError("bad streaminfo length")
            cursor = end_offset
            packed = int.from_bytes(body[10:18], "big")
            record["streaminfo"] = {
                "min_block_size": int.from_bytes(body[0:2], "big"),
                "max_block_size": int.from_bytes(body[2:4], "big"),
                "min_frame_size": int.from_bytes(body[4:7], "big"),
                "max_frame_size": int.from_bytes(body[7:10], "big"),
                "sample_rate": packed >> 44,
                "channels": ((packed >> 41) & 0x7) + 1,
                "bits_per_sample": ((packed >> 36) & 0x1F) + 1,
                "total_samples": packed & ((1 << 36) - 1),
                "md5_hex": body[18:34].hex(),
            }
        elif block_type == 4:
            vendor_length = int.from_bytes(body[0:4], "little")
            vendor = body[4 : 4 + vendor_length]
            cursor = body_offset + 4 + vendor_length
            comment_count = int.from_bytes(data[cursor : cursor + 4], "little")
            cursor += 4
            comments = []
            for index in range(comment_count):
                comment_length = int.from_bytes(
                    data[cursor : cursor + 4], "little"
                )
                cursor += 4
                text = data[cursor : cursor + comment_length]
                comments.append(
                    {
                        "index": index,
                        "offset": cursor,
                        "length": comment_length,
                        "text": text.decode("utf-8"),
                        "hex": text.hex(),
                    }
                )
                cursor += comment_length
            record["vorbis_comment"] = {
                "vendor": {
                    "offset": body_offset + 4,
                    "length": vendor_length,
                    "text": vendor.decode("utf-8"),
                    "hex": vendor.hex(),
                },
                "comments": comments,
            }
        elif block_type == 6:
            def be32_at(offset: int) -> int:
                return int.from_bytes(data[offset : offset + 4], "big")

            picture_type_offset = cursor
            picture_type = be32_at(cursor)
            cursor += 4
            mime_length_offset = cursor
            mime_length = be32_at(cursor)
            cursor += 4
            mime_offset = cursor
            mime = data[cursor : cursor + mime_length]
            cursor += mime_length
            description_length_offset = cursor
            description_length = be32_at(cursor)
            cursor += 4
            description_offset = cursor
            description = data[cursor : cursor + description_length]
            cursor += description_length
            width_offset = cursor
            width = be32_at(cursor)
            cursor += 4
            height_offset = cursor
            height = be32_at(cursor)
            cursor += 4
            depth_offset = cursor
            depth = be32_at(cursor)
            cursor += 4
            colors_offset = cursor
            colors = be32_at(cursor)
            cursor += 4
            image_length_offset = cursor
            image_length = be32_at(cursor)
            cursor += 4
            image_data_offset = cursor
            cursor += image_length
            record["picture"] = {
                "picture_type": picture_type,
                "mime": {
                    "offset": mime_offset,
                    "length": mime_length,
                    "text": mime.decode("utf-8"),
                    "hex": mime.hex(),
                },
                "description": {
                    "offset": description_offset,
                    "length": description_length,
                    "text": description.decode("utf-8"),
                    "hex": description.hex(),
                },
                "width": width,
                "height": height,
                "color_depth": depth,
                "colors_used": colors,
                "image_length": image_length,
                "picture_type_offset": picture_type_offset,
                "mime_length_offset": mime_length_offset,
                "description_length_offset": description_length_offset,
                "width_offset": width_offset,
                "height_offset": height_offset,
                "color_depth_offset": depth_offset,
                "colors_used_offset": colors_offset,
                "image_length_offset": image_length_offset,
                "image_data_offset": image_data_offset,
            }
        else:
            cursor = end_offset

        if cursor != end_offset:
            raise ValueError(
                f"block {block_type} consumed {cursor - body_offset} "
                f"of {length} body bytes"
            )
        blocks.append(record)
        position = end_offset
        if last:
            break

    return {"blocks": blocks, "metadata_end_offset": position}


class Acceptance:
    def __init__(self) -> None:
        self.checks: list[dict[str, Any]] = []

    def check(self, name: str, condition: bool, detail: Any = "") -> None:
        ok = bool(condition)
        self.checks.append(
            {
                "name": name,
                "ok": ok,
                "detail": str(detail)[:1200],
            }
        )
        if not ok:
            print(f"FAIL {name}: {detail}", file=sys.stderr)

    def run_check(
        self, path: Path, chunk_size: int = 16384, full_file: bool = False
    ) -> tuple[subprocess.CompletedProcess[str], dict[str, Any] | None]:
        arguments = [
            str(CLI),
            "check",
            str(path),
            "--chunk-size",
            str(chunk_size),
            "--format",
            "json",
        ]
        if full_file:
            arguments.append("--full-file")
        process = subprocess.run(
            arguments, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        )
        try:
            report = json.loads(process.stdout)
        except json.JSONDecodeError:
            report = None
        return process, report

    def expect_failure(
        self,
        path: Path,
        expected_name: str,
        chunk_size: int = 1,
    ) -> dict[str, Any] | None:
        process, report = self.run_check(path, chunk_size)
        self.check(
            f"failure_{path.stem}_exit",
            process.returncode == 2,
            f"rc={process.returncode} stdout={process.stdout[:300]} "
            f"stderr={process.stderr[:300]}",
        )
        self.check(
            f"failure_{path.stem}_json",
            report is not None and report.get("ok") is False,
            process.stdout[:500],
        )
        error = report.get("error") if report else None
        self.check(
            f"failure_{path.stem}_code",
            error is not None and error.get("name") == expected_name,
            error,
        )
        return error

    def ensure_build(self) -> None:
        result = subprocess.run(["make", "all"], cwd=ROOT, text=True)
        self.check("make_all", result.returncode == 0, result.returncode)
        unit = subprocess.run(
            [str(C_TESTS)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )
        self.check(
            "c_unit_tests",
            unit.returncode == 0,
            unit.stdout.strip().splitlines()[-1:] or unit.stdout[-1000:],
        )

    def run(self) -> int:
        ARTIFACTS.mkdir(parents=True, exist_ok=True)
        self.ensure_build()
        if not CLI.exists():
            self.check("cli_exists", False, CLI)
            return self.write_report()

        with tempfile.TemporaryDirectory(prefix="flacmeta-accept-") as temp:
            temp_dir = Path(temp)
            rich = build_rich()
            rich_path = temp_dir / "rich.flac"
            rich_path.write_bytes(rich)
            reference = reference_parse(rich)

            baseline: dict[str, Any] | None = None
            for chunk_size in (1, 2, 3, 5, 7, 16, 64, 257, 4096, 65536):
                process, report = self.run_check(rich_path, chunk_size)
                self.check(
                    f"rich_chunk_{chunk_size}_success",
                    process.returncode == 0 and report is not None
                    and report.get("ok") is True,
                    process.stderr or process.stdout[:500],
                )
                if report is None:
                    continue
                if baseline is None:
                    baseline = report
                else:
                    self.check(
                        f"rich_chunk_{chunk_size}_json_identical",
                        report == baseline,
                        "JSON report differs from whole/large-chunk baseline",
                    )

            assert baseline is not None
            stdin_process = subprocess.run(
                [
                    str(CLI),
                    "check",
                    "-",
                    "--chunk-size",
                    "37",
                    "--format",
                    "json",
                ],
                input=rich,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            try:
                stdin_report = json.loads(stdin_process.stdout)
            except json.JSONDecodeError:
                stdin_report = None
            self.check(
                "stdin_stream_chunk_equivalent",
                stdin_process.returncode == 0 and stdin_report == baseline,
                stdin_process.stderr or stdin_process.stdout[:300],
            )
            self.check("rich_block_count", baseline["block_count"] == 5)
            self.check(
                "rich_end_offset",
                baseline["metadata_end_offset"] == len(rich) == 387,
                baseline["metadata_end_offset"],
            )
            for index, expected_block in enumerate(reference["blocks"]):
                actual = baseline["blocks"][index]
                for field in (
                    "index",
                    "type",
                    "last",
                    "length",
                    "header_offset",
                    "body_offset",
                    "end_offset",
                ):
                    self.check(
                        f"block_{index}_{field}",
                        actual[field] == expected_block[field],
                        f"actual={actual[field]} expected={expected_block[field]}",
                    )

            streaminfo = baseline["blocks"][0]["detail"]["streaminfo"]
            expected_si = reference["blocks"][0]["streaminfo"]
            for field, expected_value in expected_si.items():
                actual_value = streaminfo.get(
                    "md5_hex" if field == "md5_hex" else field
                )
                self.check(
                    f"streaminfo_{field}",
                    actual_value == expected_value,
                    f"actual={actual_value!r} expected={expected_value!r}",
                )

            vorbis = baseline["blocks"][3]["detail"]["vorbis_comment"]
            expected_vorbis = reference["blocks"][3]["vorbis_comment"]
            self.check(
                "vorbis_vendor",
                vorbis["vendor"] == expected_vorbis["vendor"],
                (vorbis["vendor"], expected_vorbis["vendor"]),
            )
            self.check(
                "vorbis_comment_count",
                len(vorbis["comments"]) == len(expected_vorbis["comments"]) == 4,
            )
            for actual_comment, expected_comment in zip(
                vorbis["comments"], expected_vorbis["comments"]
            ):
                self.check(
                    f"vorbis_comment_{expected_comment['index']}",
                    actual_comment == expected_comment,
                    (actual_comment, expected_comment),
                )

            picture = baseline["blocks"][4]["detail"]["picture"]
            expected_picture = reference["blocks"][4]["picture"]
            for field, expected_value in expected_picture.items():
                self.check(
                    f"picture_{field}",
                    picture.get(field) == expected_value,
                    f"actual={picture.get(field)!r} expected={expected_value!r}",
                )

            cut_points = [
                0, 1, 3, 4, 5, 6, 41, 42, 43, 82, 83, 214, 215, 219,
                300, 301, 304, 305, 350, 351, 354, 355, 386,
            ]
            for cut in cut_points:
                path = temp_dir / f"truncated-{cut}.flac"
                path.write_bytes(rich[:cut])
                small_process, small_report = self.run_check(path, 1)
                large_process, large_report = self.run_check(path, 65536)
                self.check(
                    f"truncation_{cut}_fails",
                    small_process.returncode == 2
                    and large_process.returncode == 2,
                    small_process.stdout[:200],
                )
                if small_report and large_report:
                    self.check(
                        f"truncation_{cut}_stable_error",
                        small_report.get("error") == large_report.get("error"),
                        (small_report.get("error"), large_report.get("error")),
                    )

            bad_length = (
                b"fLaC"
                + block(0, False, streaminfo_body())
                + block_header(1, False, 0xFFFFFF)
                + b"\0" * 16
            )
            bad_length_path = temp_dir / "length-out-of-bounds.flac"
            bad_length_path.write_bytes(bad_length)
            self.expect_failure(
                bad_length_path, "BlockLengthOutOfBounds", chunk_size=1
            )

            duplicate_last = (
                b"fLaC"
                + block(0, True, streaminfo_body())
                + block(1, False, b"")
            )
            duplicate_path = temp_dir / "duplicate-last.flac"
            duplicate_path.write_bytes(duplicate_last)
            duplicate_error = self.expect_failure(
                duplicate_path, "DuplicateLastBlock", chunk_size=1
            )
            self.check(
                "duplicate_last_offset",
                duplicate_error is not None and duplicate_error.get("offset") == 42,
                duplicate_error,
            )

            bad_index = (
                b"fLaC"
                + block(0, False, streaminfo_body())
                + block(4, False, u32le(0) + u32le(1_000_000))
            )
            bad_index_path = temp_dir / "comment-index-out-of-bounds.flac"
            bad_index_path.write_bytes(bad_index)
            self.expect_failure(bad_index_path, "IndexOutOfBounds", chunk_size=1)

            unknown_boundary = (
                b"fLaC"
                + block(0, False, streaminfo_body())
                + block(100, False, b"fLaC" + bytes([0x84, 0, 0x12, 0x34]) + b"X" * 15)
                + block(1, True, b"")
            )
            unknown_path = temp_dir / "unknown-boundary.flac"
            unknown_path.write_bytes(unknown_boundary)
            unknown_process, unknown_report = self.run_check(unknown_path, 7)
            self.check(
                "unknown_block_boundary_success",
                unknown_process.returncode == 0
                and unknown_report is not None
                and unknown_report["block_count"] == 3,
                unknown_process.stdout[:500],
            )
            if unknown_report:
                self.check(
                    "unknown_block_next_offset",
                    unknown_report["blocks"][1]["end_offset"]
                    == unknown_report["blocks"][2]["header_offset"],
                )

            shifted_a = build_rich(padding_length=64)
            shifted_b = build_rich(padding_length=128)
            shifted_a_path = temp_dir / "picture-offset-a.flac"
            shifted_b_path = temp_dir / "picture-offset-b.flac"
            shifted_a_path.write_bytes(shifted_a)
            shifted_b_path.write_bytes(shifted_b)
            _, report_a = self.run_check(shifted_a_path, 1)
            _, report_b = self.run_check(shifted_b_path, 1)
            self.check("offset_variant_a_parses", report_a is not None)
            self.check("offset_variant_b_parses", report_b is not None)
            if report_a and report_b:
                offset_a = report_a["blocks"][-1]["detail"]["picture"][
                    "image_data_offset"
                ]
                offset_b = report_b["blocks"][-1]["detail"]["picture"][
                    "image_data_offset"
                ]
                self.check("same_block_count", report_a["block_count"] ==
                           report_b["block_count"] == 5)
                self.check("picture_offsets_differ", offset_a != offset_b,
                           (offset_a, offset_b))
                self.check("picture_offset_expected_values",
                           (offset_a, offset_b) == (291, 355),
                           (offset_a, offset_b))
                fingerprint_a = __import__("hashlib").sha256(
                    json.dumps(
                        report_a, sort_keys=True, separators=(",", ":"),
                        ensure_ascii=False,
                    ).encode()
                ).hexdigest()
                fingerprint_b = __import__("hashlib").sha256(
                    json.dumps(
                        report_b, sort_keys=True, separators=(",", ":"),
                        ensure_ascii=False,
                    ).encode()
                ).hexdigest()
                self.check(
                    "offset_change_changes_canonical_fingerprint",
                    fingerprint_a != fingerprint_b,
                    (fingerprint_a, fingerprint_b),
                )

            full_file = rich + b"\xff\xf8" + b"\0" * 2048
            full_path = temp_dir / "with-audio-tail.flac"
            full_path.write_bytes(full_file)
            default_process, default_report = self.run_check(full_path, 4096)
            prefix_process, prefix_report = self.run_check(
                full_path, 4096, full_file=True
            )
            self.check(
                "strict_rejects_audio_tail_as_metadata",
                default_process.returncode == 2
                and default_report is not None
                and default_report["error"]["name"] == "DuplicateLastBlock",
                default_process.stdout[:300],
            )
            self.check(
                "full_file_mode_stops_after_last_metadata",
                prefix_process.returncode == 0
                and prefix_report is not None
                and prefix_report["metadata_end_offset"] == 387,
                prefix_process.stderr or prefix_process.stdout[:300],
            )

        benchmark_report = ARTIFACTS / "benchmark-report.json"
        benchmark_process = subprocess.run(
            [
                str(CLI),
                "bench",
                "--bytes",
                "67108864",
                "--chunk-size",
                "65536",
                "--rounds",
                "5",
                "--warmup",
                "1",
                "--gate-mbps",
                "300",
                "--report",
                str(benchmark_report),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        self.check(
            "benchmark_exit",
            benchmark_process.returncode == 0,
            benchmark_process.stdout + benchmark_process.stderr,
        )
        benchmark: dict[str, Any] = {}
        if benchmark_report.exists():
            benchmark = json.loads(benchmark_report.read_text())
            median = benchmark.get("throughput_mbps_decimal", {}).get("median", 0)
            state_bytes = benchmark.get("parser_state_bytes", 0)
            self.check("benchmark_throughput_300_mbps", median >= 300, median)
            self.check("benchmark_state_under_64k", state_bytes < 65536, state_bytes)

        return self.write_report(benchmark)

    def write_report(self, benchmark: dict[str, Any] | None = None) -> int:
        passed = all(check["ok"] for check in self.checks)
        report = {
            "uid": "5-0040",
            "ok": passed,
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "check_count": len(self.checks),
            "failure_count": sum(not check["ok"] for check in self.checks),
            "checks": self.checks,
            "benchmark": benchmark or {},
        }
        ARTIFACTS.mkdir(parents=True, exist_ok=True)
        (ARTIFACTS / "acceptance-report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n"
        )
        print(
            f"acceptance: {len(self.checks)} checks, "
            f"{report['failure_count']} failures; report="
            f"{ARTIFACTS / 'acceptance-report.json'}"
        )
        return 0 if passed else 1


def main() -> int:
    acceptance = Acceptance()
    try:
        return acceptance.run()
    except Exception as exc:  # noqa: BLE001 - report stable acceptance failure
        print(f"acceptance harness error: {exc}", file=sys.stderr)
        acceptance.check("harness_exception", False, repr(exc))
        return acceptance.write_report()


if __name__ == "__main__":
    raise SystemExit(main())
