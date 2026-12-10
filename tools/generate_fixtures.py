#!/usr/bin/env python3
"""Generate small deterministic Zstandard navigation fixtures.

The generator uses only the standard library.  It intentionally builds
syntactically navigable frames without implementing Zstandard compression;
block payloads are opaque bytes because the navigator only skips them.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ZSTD_MAGIC = bytes([0x28, 0xB5, 0x2F, 0xFD])
SKIP_MAGIC = bytes([0x50, 0x2A, 0x4D, 0x18])


def le24(value: int) -> bytes:
    return bytes([value & 0xFF, (value >> 8) & 0xFF, (value >> 16) & 0xFF])


def le32(value: int) -> bytes:
    return value.to_bytes(4, "little", signed=False)


def garbage(length: int, seed: int = 0x5A) -> bytes:
    return bytes(((i * 37 + seed * 13 + (i >> 4) * 11) & 0xFF)
                 for i in range(length))


class StreamBuilder:
    def __init__(self) -> None:
        self.data = bytearray()
        self.expectations: dict[str, object] = {}

    def append(self, chunk: bytes) -> int:
        offset = len(self.data)
        self.data.extend(chunk)
        return offset

    def zstd_frame(self, *, descriptor: int | None = None,
                   window_descriptor: int | None = None,
                   dictionary_id: int | None = None,
                   dictionary_size: int = 0,
                   content_size: int | None = None,
                   content_size_bytes: int = 0,
                   checksum: int | None = None,
                   blocks: list[tuple[int, int, bytes | None]] | None = None,
                   name: str | None = None) -> dict[str, int]:
        start = len(self.data)
        self.append(ZSTD_MAGIC)
        if descriptor is None:
            descriptor = 0x20
            if checksum is not None:
                descriptor |= 0x04
            if dictionary_size:
                descriptor |= {1: 1, 2: 2, 4: 3}[dictionary_size]
            if content_size_bytes:
                descriptor |= {1: 0x00, 2: 0x40, 4: 0x80, 8: 0xC0}[content_size_bytes]
        self.append(bytes([descriptor]))
        if (descriptor & 0x20) == 0 and window_descriptor is not None:
            self.append(bytes([window_descriptor]))
        if dictionary_id is not None and dictionary_size:
            self.append(dictionary_id.to_bytes(dictionary_size, "little"))
        if content_size is not None and content_size_bytes:
            value = content_size - 256 if content_size_bytes == 2 else content_size
            self.append(value.to_bytes(content_size_bytes, "little"))

        block_specs = blocks or [(0, 0, b"")]
        block_count = 0
        for index, (block_type, size, payload) in enumerate(block_specs):
            last = 1 if index == len(block_specs) - 1 else 0
            header = last | ((block_type & 3) << 1) | ((size & 0x1FFFFF) << 3)
            self.append(le24(header))
            block_count += 1
            if block_type == 1:
                self.append(payload if payload is not None else b"\x55")
            elif block_type in (0, 2):
                if payload is None:
                    payload = bytes((i * 7 + block_type) & 0xFF for i in range(size))
                if len(payload) != size:
                    raise ValueError("raw/compressed payload length must match block size")
                self.append(payload)

        if checksum is not None:
            self.append(le32(checksum))

        spec = {
            "start": start,
            "end": len(self.data),
            "block_count": block_count,
            "descriptor": descriptor,
        }
        if name:
            self.expectations[name] = spec
        return spec

    def skippable_frame(self, payload: bytes, *, magic: bytes = SKIP_MAGIC,
                        name: str | None = None) -> dict[str, int]:
        start = len(self.data)
        self.append(magic)
        self.append(le32(len(payload)))
        self.append(payload)
        spec = {"start": start, "end": len(self.data), "payload_size": len(payload)}
        if name:
            self.expectations[name] = spec
        return spec

    def bytes(self) -> bytes:
        return bytes(self.data)


def build_scenarios(out_dir: Path) -> dict[str, dict[str, object]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, dict[str, object]] = {}

    # A small valid frame with a 1 KiB window, dictionary ID and checksum.
    b = StreamBuilder()
    first = b.zstd_frame(
        descriptor=0x47,  # non-single, FCS flag 1 (2 bytes), checksum, DID flag 3
        window_descriptor=0x07,   # window = 1024 + 896 = 1920
        dictionary_id=0x12345678, dictionary_size=4,
        content_size=300, content_size_bytes=2,
        checksum=0x01020304,
        blocks=[(0, 4, b"zfn!")], name="first")
    second = b.zstd_frame(
        descriptor=0x64,  # single, FCS 2 bytes, checksum
        content_size=300, content_size_bytes=2,
        checksum=0xAABBCCDD,
        blocks=[(0, 100, bytes(range(100))),
                (1, 1000, b"\x7E"),
                (2, 12, b"comp-block01")],
        name="second")
    b.skippable_frame(b"metadata", magic=bytes([0x5F, 0x2A, 0x4D, 0x18]), name="skip")
    (out_dir / "valid-mixed.bin").write_bytes(b.bytes())
    manifest["valid-mixed.bin"] = {"expectations": b.expectations, "expect_exit": 0}

    # Empty frame, repeated empty frame, then a normal duplicate pair.
    b = StreamBuilder()
    empty = b.zstd_frame(descriptor=0x24, content_size=0, content_size_bytes=1,
                         checksum=0xDEADBEEF, blocks=[(0, 0, b"")], name="empty")
    empty_dup = b.zstd_frame(descriptor=0x24, content_size=0, content_size_bytes=1,
                             checksum=0xDEADBEEF, blocks=[(0, 0, b"")], name="empty-dup")
    tiny = b.zstd_frame(descriptor=0x20, content_size=3, content_size_bytes=1,
                         blocks=[(0, 3, b"abc")], name="tiny")
    tiny_dup = b.zstd_frame(descriptor=0x20, content_size=3, content_size_bytes=1,
                            blocks=[(0, 3, b"abc")], name="tiny-dup")
    (out_dir / "empty-duplicate.bin").write_bytes(b.bytes())
    manifest["empty-duplicate.bin"] = {"expectations": b.expectations, "expect_exit": 0}

    # One undecodable garbage packet between two valid frames.
    b = StreamBuilder()
    a = b.zstd_frame(descriptor=0x20, content_size=2, content_size_bytes=1,
                     blocks=[(0, 2, b"AA")], name="a")
    bad_start = len(b.data)
    b.append(garbage(48, 1))
    bad_end = len(b.data)
    c = b.zstd_frame(descriptor=0x20, content_size=2, content_size_bytes=1,
                     blocks=[(0, 2, b"CC")], name="c")
    d = b.zstd_frame(descriptor=0x20, content_size=2, content_size_bytes=1,
                     blocks=[(0, 2, b"DD")], name="d")
    (out_dir / "bad-garbage-between.bin").write_bytes(b.bytes())
    manifest["bad-garbage-between.bin"] = {
        "expectations": b.expectations, "expect_exit": 3,
        "bad_packets": [{"start": bad_start, "end": bad_end, "code": "invalid_magic"}],
    }

    # A complete bad Zstd frame with a reserved block type is followed by C.
    b = StreamBuilder()
    a = b.zstd_frame(descriptor=0x20, content_size=1, content_size_bytes=1,
                     blocks=[(0, 1, b"A")], name="a")
    bad_start = len(b.data)
    b.append(ZSTD_MAGIC)
    b.append(bytes([0x00]))          # non-single descriptor, no optional fields
    b.append(bytes([0x00]))          # window descriptor: 1 KiB
    b.append(le24(0x07))             # last reserved block type 3, size 0
    b.append(garbage(16, 2))
    bad_end = len(b.data)
    c = b.zstd_frame(descriptor=0x20, content_size=1, content_size_bytes=1,
                     blocks=[(0, 1, b"C")], name="c")
    (out_dir / "bad-reserved-block-between.bin").write_bytes(b.bytes())
    manifest["bad-reserved-block-between.bin"] = {
        "expectations": b.expectations, "expect_exit": 3,
        "bad_packets": [{"start": bad_start, "end": c["start"],
                         "code": "reserved_block_type"}],
    }

    # A forged magic/header inside garbage must not become the next frame.
    b = StreamBuilder()
    a = b.zstd_frame(descriptor=0x20, content_size=1, content_size_bytes=1,
                     blocks=[(0, 1, b"A")], name="a")
    bad_start = len(b.data)
    b.append(garbage(8, 3))
    forged_start = len(b.data)
    b.append(ZSTD_MAGIC)
    b.append(bytes([0x08]))          # reserved descriptor bit 3
    b.append(garbage(8, 4))
    b.append(garbage(16, 5))
    bad_end_before_c = len(b.data)
    c = b.zstd_frame(descriptor=0x20, content_size=1, content_size_bytes=1,
                     blocks=[(0, 1, b"C")], name="c")
    (out_dir / "forged-header-between.bin").write_bytes(b.bytes())
    manifest["forged-header-between.bin"] = {
        "expectations": b.expectations, "expect_exit": 3,
        "bad_packets": [{"start": bad_start, "end": c["start"],
                         "code": "invalid_magic", "forged_start": forged_start}],
        "forged_must_not_be_frame": forged_start,
    }

    # Reserved block type with the maximum 21-bit size must not skip into C.
    b = StreamBuilder()
    a = b.zstd_frame(descriptor=0x20, content_size=1, content_size_bytes=1,
                     blocks=[(0, 1, b"A")], name="a")
    bad_start = len(b.data)
    b.append(ZSTD_MAGIC)
    b.append(bytes([0x00, 0x00]))
    b.append(bytes([0xFF, 0xFF, 0xFF]))  # last + reserved type + max Block_Size
    c = b.zstd_frame(descriptor=0x20, content_size=1, content_size_bytes=1,
                     blocks=[(0, 1, b"C")], name="c")
    (out_dir / "unknown-block-oversize.bin").write_bytes(b.bytes())
    manifest["unknown-block-oversize.bin"] = {
        "expectations": b.expectations, "expect_exit": 3,
        "bad_packets": [{"start": bad_start, "end": c["start"],
                         "code": "reserved_block_type"}],
    }

    # Two independent bad intervals separated by a valid frame.
    b = StreamBuilder()
    a = b.zstd_frame(descriptor=0x20, content_size=1, content_size_bytes=1,
                     blocks=[(0, 1, b"A")], name="a")
    bad1_start = len(b.data); b.append(garbage(24, 6)); bad1_end = len(b.data)
    c = b.zstd_frame(descriptor=0x20, content_size=1, content_size_bytes=1,
                     blocks=[(0, 1, b"C")], name="c")
    bad2_start = len(b.data)
    b.append(ZSTD_MAGIC + bytes([0x00, 0x00]) + le24(0x07) + garbage(8, 7))
    e = b.zstd_frame(descriptor=0x20, content_size=1, content_size_bytes=1,
                     blocks=[(0, 1, b"E")], name="e")
    (out_dir / "multiple-bad-packets.bin").write_bytes(b.bytes())
    manifest["multiple-bad-packets.bin"] = {
        "expectations": b.expectations, "expect_exit": 3,
        "bad_packets": [
            {"start": bad1_start, "end": c["start"], "code": "invalid_magic"},
            {"start": bad2_start, "end": e["start"], "code": "reserved_block_type"},
        ],
    }

    # Leading and trailing non-frame bytes.
    b = StreamBuilder()
    lead_start = 0
    b.append(garbage(12, 8))
    a = b.zstd_frame(descriptor=0x20, content_size=1, content_size_bytes=1,
                     blocks=[(0, 1, b"A")], name="a")
    trail_start = len(b.data)
    b.append(garbage(20, 9))
    (out_dir / "leading-trailing-garbage.bin").write_bytes(b.bytes())
    manifest["leading-trailing-garbage.bin"] = {
        "expectations": b.expectations, "expect_exit": 3,
        "bad_packets": [
            {"start": lead_start, "end": a["start"], "code": "invalid_magic"},
            {"start": trail_start, "end": len(b.data), "code": "invalid_magic"},
        ],
    }

    # Truncated single frame at several cut points are created by run_all tests.
    b = StreamBuilder()
    full = b.zstd_frame(descriptor=0x64, content_size=300, content_size_bytes=2,
                        checksum=0x12345678,
                        blocks=[(0, 64, bytes((i * 3) & 0xFF for i in range(64))),
                                (2, 19, b"opaque-compressed!!")], name="full")
    (out_dir / "truncated-frame-full.bin").write_bytes(b.bytes())
    manifest["truncated-frame-full.bin"] = {
        "expectations": {"full": full}, "expect_exit": 0, "truncation_source": True}

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("tests/fixtures/streams"))
    args = parser.parse_args()
    manifest = build_scenarios(args.out)
    print(f"generated {len(manifest)} scenarios in {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
