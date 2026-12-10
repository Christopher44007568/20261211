#!/usr/bin/env python3
"""End-to-end acceptance tests for the plystream CLI.

The fixtures are generated independently from the C++ parser. The script uses
only the Python standard library and the already built release binary.
"""

from __future__ import annotations

import json
import os
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BINARY = ROOT / "build" / "plystream"


def header_text(encoding: str, vertex_count: int, face_count: int) -> str:
    return (
        "ply\n"
        f"format {encoding} 1.0\n"
        "comment python acceptance fixture\n"
        f"element vertex {vertex_count}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property float unknown_float\n"
        "property uchar unknown_byte\n"
        "property int32 custom\n"
        f"element face {face_count}\n"
        "property list uchar int32 vertex_indices\n"
        "end_header\n"
    )


def vertex_record(
    index: int, endian: str, *, unknown_float: float = 0.25
) -> bytes:
    prefix = "<" if endian == "le" else ">"
    return struct.pack(
        prefix + "ffffBi",
        float(index),
        float(index + 1),
        float(index + 2),
        unknown_float,
        index % 256,
        -index if index % 2 else index,
    )


def face_record(indices: tuple[int, ...], endian: str) -> bytes:
    prefix = "<" if endian == "le" else ">"
    return struct.pack(prefix + "B", len(indices)) + b"".join(
        struct.pack(prefix + "i", index) for index in indices
    )


def write_binary_mesh(
    path: Path,
    encoding_name: str,
    endian: str,
    vertex_count: int = 3,
    face_indices: tuple[tuple[int, ...], ...] = ((0, 1, 2),),
    *,
    header_vertex_count: int | None = None,
    header_face_count: int | None = None,
    replace_format: str | None = None,
    data: bytes | None = None,
) -> Path:
    declared_vertices = (
        vertex_count if header_vertex_count is None else header_vertex_count
    )
    declared_faces = (
        len(face_indices) if header_face_count is None else header_face_count
    )
    format_name = replace_format or encoding_name
    header = header_text(format_name, declared_vertices, declared_faces).encode()
    if data is None:
        payload = b"".join(
            vertex_record(i, endian) for i in range(vertex_count)
        )
        payload += b"".join(
            face_record(indices, endian) for indices in face_indices
        )
    else:
        payload = data
    path.write_bytes(header + payload)
    return path


def write_ascii_mesh(path: Path, indices: tuple[int, ...] = (0, 1, 2)) -> Path:
    header = header_text("ascii", 3, 1)
    rows = [
        "0.0 1.0 2.0 0.25 0 0",
        "1.0 2.0 3.0 0.25 1 -1",
        "2.0 3.0 4.0 0.25 2 2",
        "3 " + " ".join(str(index) for index in indices),
    ]
    path.write_text(header + "\n".join(rows) + "\n", encoding="utf-8")
    return path


class PlyCliAcceptance(unittest.TestCase):
    def setUp(self) -> None:
        if not BINARY.is_file() or not os.access(BINARY, os.X_OK):
            self.skipTest("build/plystream is not executable; run run_tests.sh first")
        self.temp = tempfile.TemporaryDirectory()
        self.directory = Path(self.temp.name)

    def tearDown(self) -> None:
        self.temp.cleanup()

    def run_check(self, path: Path, *args: str) -> tuple[subprocess.CompletedProcess[str], dict]:
        process = subprocess.run(
            [str(BINARY), "check", str(path), *args],
            check=False,
            text=True,
            capture_output=True,
            timeout=30,
        )
        try:
            report = json.loads(process.stdout)
        except json.JSONDecodeError as exc:
            raise AssertionError(
                f"CLI did not emit JSON for {path}: rc={process.returncode}\n"
                f"stdout={process.stdout!r}\nstderr={process.stderr!r}"
            ) from exc
        return process, report

    def assert_error_code(self, path: Path, code: str, *args: str) -> dict:
        process, report = self.run_check(path, *args)
        self.assertEqual(process.returncode, 2, process.stdout + process.stderr)
        self.assertFalse(report.get("ok", True))
        self.assertEqual(report["error"]["code"], code, report)
        return report["error"]

    def test_le_cli_report_and_exact_face_indices(self) -> None:
        path = write_binary_mesh(
            self.directory / "triangle-le.ply",
            "binary_little_endian",
            "le",
            face_indices=((0, 1, 2),),
        )
        process, report = self.run_check(path, "--emit-faces")
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertTrue(report["ok"])
        self.assertEqual(report["format"], "binary_little_endian")
        self.assertEqual(report["elements"][0]["count"], 3)
        self.assertEqual(len(report["elements"][0]["properties"]), 6)
        self.assertEqual(report["stats"]["records"], 4)
        self.assertEqual(report["stats"]["scalar_values"], 18)
        self.assertEqual(report["stats"]["lists"], 1)
        self.assertEqual(report["stats"]["list_items"], 3)
        self.assertEqual(report["stats"]["face_index_count"], 3)
        self.assertEqual(report["stats"]["face_index_min"], 0)
        self.assertEqual(report["stats"]["face_index_max"], 2)
        self.assertTrue(report["stats"]["face_bounds_checked"])
        self.assertEqual(report["face_indices"], [[0, 1, 2]])
        self.assertLess(report["resource"]["stream_state_bytes"], 1024 * 1024)

    def test_le_be_and_ascii_share_semantic_fingerprints(self) -> None:
        le = write_binary_mesh(
            self.directory / "le.ply", "binary_little_endian", "le"
        )
        be = write_binary_mesh(
            self.directory / "be.ply", "binary_big_endian", "be"
        )
        ascii_path = write_ascii_mesh(self.directory / "ascii.ply")

        _, le_report = self.run_check(le)
        _, be_report = self.run_check(be)
        _, ascii_report = self.run_check(ascii_path)

        self.assertEqual(
            le_report["stats"]["data_fingerprint"],
            be_report["stats"]["data_fingerprint"],
        )
        self.assertEqual(
            le_report["stats"]["data_fingerprint"],
            ascii_report["stats"]["data_fingerprint"],
        )
        self.assertEqual(
            le_report["stats"]["face_index_fingerprint"],
            be_report["stats"]["face_index_fingerprint"],
        )
        self.assertEqual(
            le_report["stats"]["face_index_fingerprint"],
            ascii_report["stats"]["face_index_fingerprint"],
        )

    def test_count_overbound_list_truncation_and_bad_bound_fail(self) -> None:
        too_many_vertices = write_binary_mesh(
            self.directory / "count.ply",
            "binary_little_endian",
            "le",
            header_vertex_count=9,
        )
        self.assert_error_code(too_many_vertices, "ElementBlockExceedsFile")

        valid = write_binary_mesh(self.directory / "valid.ply",
                                  "binary_little_endian", "le")
        truncated = self.directory / "truncated.ply"
        truncated.write_bytes(valid.read_bytes()[:-2])
        self.assert_error_code(truncated, "TruncatedData")

        out_of_bounds = write_binary_mesh(
            self.directory / "oob.ply",
            "binary_little_endian",
            "le",
            face_indices=((3, 0, 1),),
        )
        self.assert_error_code(out_of_bounds, "FaceIndexOutOfBounds")

    def test_endian_label_change_without_data_conversion_fails(self) -> None:
        path = write_binary_mesh(
            self.directory / "mislabeled-endian.ply",
            "binary_big_endian",
            "le",
            replace_format="binary_big_endian",
        )
        self.assert_error_code(path, "FaceIndexOutOfBounds")

    def test_same_vertex_count_changed_face_indices_change_report(self) -> None:
        first = write_binary_mesh(
            self.directory / "faces-a.ply",
            "binary_little_endian",
            "le",
            face_indices=((0, 1, 2),),
        )
        second = write_binary_mesh(
            self.directory / "faces-b.ply",
            "binary_little_endian",
            "le",
            face_indices=((2, 0, 1),),
        )
        _, first_report = self.run_check(first, "--emit-faces")
        _, second_report = self.run_check(second, "--emit-faces")
        self.assertEqual(first_report["elements"][0]["count"],
                         second_report["elements"][0]["count"])
        self.assertNotEqual(
            first_report["stats"]["face_index_fingerprint"],
            second_report["stats"]["face_index_fingerprint"],
        )
        self.assertEqual(first_report["face_indices"], [[0, 1, 2]])
        self.assertEqual(second_report["face_indices"], [[2, 0, 1]])

    def test_trailing_bytes_and_small_buffer(self) -> None:
        valid = write_binary_mesh(self.directory / "trailing.ply",
                                  "binary_little_endian", "le")
        with valid.open("ab") as handle:
            handle.write(b"\x00")
        self.assert_error_code(valid, "TrailingData")

        large = self.directory / "large.ply"
        vertex_count = 2000
        face_count = 4000
        header = header_text("binary_little_endian", vertex_count, face_count).encode()
        payload = b"".join(
            vertex_record(i, "le", unknown_float=float(i) / 1000)
            for i in range(vertex_count)
        )
        payload += b"".join(
            face_record(((3 * i) % vertex_count,
                         (3 * i + 1) % vertex_count,
                         (3 * i + 2) % vertex_count), "le")
            for i in range(face_count)
        )
        large.write_bytes(header + payload)
        process, report = self.run_check(large, "--buffer-kib", "1")
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertEqual(report["stats"]["face_index_count"], face_count * 3)
        self.assertLess(report["stats"]["face_index_max"], vertex_count)
        self.assertLess(report["resource"]["stream_state_bytes"], 1024 * 1024)
if __name__ == "__main__":
    unittest.main(verbosity=2)
