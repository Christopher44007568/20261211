from __future__ import annotations

import os
import tempfile
import unittest

import sys

sys.path.insert(0, os.path.dirname(__file__))

from fixtures import build_database, control, encode, one_record_database, pointer

from mmdbreader import (
    CorruptPointerError,
    CycleError,
    Reader,
    ReaderClosedError,
    TruncatedDataError,
)


class ReaderTests(unittest.TestCase):
    def test_record_sizes_and_ip_versions(self) -> None:
        for record_size in (24, 28, 32):
            with self.subTest(record_size=record_size):
                data, _ = one_record_database(
                    "net", ip_version=4, record_size=record_size
                )
                with Reader(data) as reader:
                    self.assertEqual(
                        reader.get_with_prefix_len("0.0.0.0"), ("net", 1)
                    )
                    self.assertEqual(
                        reader.get_with_prefix_len("128.0.0.0"), (None, 1)
                    )
                    self.assertEqual(reader.record_size, record_size)

                data, _ = one_record_database(
                    "v6", ip_version=6, record_size=record_size
                )
                with Reader(data) as reader:
                    self.assertEqual(
                        reader.get_with_prefix_len("::"), ("v6", 1)
                    )
                    self.assertEqual(
                        reader.get_with_prefix_len("8000::"), (None, 1)
                    )

    def test_ipv4_in_ipv6_full_and_fast_paths(self) -> None:
        node_count = 97
        empty = node_count
        data = encode("ipv4")
        data_pointer = node_count + 16
        records = [0] * (node_count * 2)
        for index in range(95):
            records[index * 2] = index + 1
            records[index * 2 + 1] = empty
        records[95 * 2] = 96
        records[95 * 2 + 1] = empty
        records[96 * 2] = data_pointer
        records[96 * 2 + 1] = empty
        database = build_database(
            records, ip_version=6, record_size=24, data=data
        )
        with Reader(database) as reader:
            self.assertEqual(reader.ipv4_start_node, 96)
            self.assertEqual(
                reader.get_with_prefix_len("0.0.0.0"), ("ipv4", 1)
            )
            self.assertEqual(
                reader.get_with_prefix_len("128.0.0.0"), (None, 1)
            )
            fast = reader.lookup_trace("0.0.0.0", from_root=False)
            full = reader.lookup_trace("0.0.0.0", from_root=True)
            self.assertEqual(fast.prefix_len, 1)
            self.assertEqual(full.prefix_len, 1)
            self.assertEqual(len(fast.path), 1)
            self.assertEqual(len(full.path), 97)
            self.assertEqual(full.path[0].depth, 0)
            self.assertEqual(full.path[-1].depth, 96)
            self.assertEqual(full.data_pointer, data_pointer)

    def test_all_data_types(self) -> None:
        value = {
            "s": "unicode! \u262f - \u266b",
            "b": b"\x00\x01",
            "t": True,
            "f": 42.123456,
            "i": 268435456,
            "l": [1, "z", False],
            "m": {"nested": {"k": 2}},
        }
        database, _ = one_record_database(value)
        with Reader(database) as reader:
            self.assertEqual(reader.get("0.0.0.0"), value)

    def test_reserved_pointer_has_record_offset(self) -> None:
        node_count = 1
        database = build_database(
            [node_count + 5, node_count],
            ip_version=4,
            data=encode("unused"),
        )
        with Reader(database) as reader:
            with self.assertRaises(CorruptPointerError) as raised:
                reader.get("0.0.0.0")
            self.assertEqual(raised.exception.offset, 0)
            self.assertIn("reserved value", str(raised.exception))

    def test_tree_cycle_terminates(self) -> None:
        node_count = 1
        database = build_database(
            [0, node_count], ip_version=4, data=encode("unused")
        )
        with Reader(database) as reader:
            with self.assertRaises(CycleError) as raised:
                reader.get("0.0.0.0")
            self.assertEqual(raised.exception.offset, 0)
            self.assertEqual(reader.get("128.0.0.0"), None)

    def test_truncated_record_does_not_guess(self) -> None:
        node_count = 1
        data = control(2, 5) + b"ab"
        database = build_database(
            [node_count + 16, node_count],
            ip_version=4,
            data=data,
        )
        with Reader(database) as reader:
            with self.assertRaises(TruncatedDataError) as raised:
                reader.get("0.0.0.0")
            self.assertEqual(raised.exception.offset, reader.data_start + 1)
            result = reader.try_lookup("0.0.0.0")
            self.assertIsNone(result.record)
            self.assertFalse(result.found)
            self.assertEqual(result.error.code, "truncated_data")
            self.assertEqual(result.error.offset, reader.data_start + 1)
            self.assertEqual(len(result.path), 1)
            self.assertEqual(result.path[0].record_offset, 0)

    def test_data_container_cycle_terminates(self) -> None:
        node_count = 1
        data = control(11, 1) + pointer(0)
        database = build_database(
            [node_count + 16, node_count],
            ip_version=4,
            data=data,
        )
        with Reader(database) as reader:
            with self.assertRaises(CycleError) as raised:
                reader.get("0.0.0.0")
            self.assertEqual(raised.exception.offset, reader.data_start + 2)

    def test_pointer_past_data_end(self) -> None:
        node_count = 1
        data = pointer(1000)
        database = build_database(
            [node_count + 16, node_count],
            ip_version=4,
            data=data,
        )
        with Reader(database) as reader:
            with self.assertRaises(CorruptPointerError) as raised:
                reader.get("0.0.0.0")
            self.assertEqual(raised.exception.offset, reader.data_start)

    def test_record_cache_returns_independent_copies(self) -> None:
        value = {"city": {"names": {"en": "Boxford"}}}
        padding = 200
        data = bytes(padding) + encode(value)
        database = build_database(
            [1 + 16 + padding, 1], ip_version=4, data=data
        )
        with Reader(database) as reader:
            first = reader.get("0.0.0.0")
            first["city"]["names"]["en"] = "mutated"
            second = reader.get("0.0.0.0")
            self.assertEqual(second["city"]["names"]["en"], "Boxford")
            self.assertGreaterEqual(reader.stats()["record_cache_entries"], 1)

    def test_cached_trace_keeps_pointer_path(self) -> None:
        node_count = 1
        data = b"\xe1" + pointer(5) + encode(42) + encode("k")
        database = build_database(
            [node_count + 16, node_count], ip_version=4, data=data
        )
        with Reader(database) as reader:
            first = reader.lookup_trace("0.0.0.0")
            cached = reader.lookup_trace("0.0.0.0")
            self.assertEqual(first.record, {"k": 42})
            self.assertEqual(len(first.pointers), 1)
            self.assertEqual(first.to_dict(), cached.to_dict())

    def test_address_cache_does_not_change_boundaries(self) -> None:
        database, _ = one_record_database("left")
        with Reader(database) as reader:
            self.assertEqual(reader.get("0.0.0.0"), "left")
            self.assertIsNone(reader.get("128.0.0.0"))
            self.assertEqual(reader.get("0.0.0.0"), "left")
            self.assertGreaterEqual(reader.stats()["address_cache_entries"], 2)

    def test_file_uses_mmap_and_metadata(self) -> None:
        database, _ = one_record_database("file")
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "test.mmdb")
            with open(path, "wb") as handle:
                handle.write(database)
            with Reader(path) as reader:
                self.assertTrue(reader.stats()["mmap"])
                self.assertEqual(reader.metadata().database_type, "Test")
                self.assertEqual(reader.get("0.0.0.0"), "file")

    def test_memoryview_input(self) -> None:
        database, _ = one_record_database("view")
        with Reader(memoryview(database)) as reader:
            self.assertEqual(reader.get("0.0.0.0"), "view")

    def test_lookup_trace_records_record_offsets(self) -> None:
        node_count = 1
        data = encode("trace")
        database = build_database(
            [node_count + 16, node_count],
            ip_version=4,
            data=data,
        )
        with Reader(database) as reader:
            result = reader.lookup_trace("0.0.0.0")
            self.assertTrue(result.found)
            self.assertEqual(result.record, "trace")
            self.assertEqual(result.prefix_len, 1)
            self.assertEqual(len(result.path), 1)
            step = result.path[0]
            self.assertEqual(step.record_offset, 0)
            self.assertEqual(step.record_value, node_count + 16)
            self.assertEqual(step.kind, "data")
            self.assertEqual(step.data_offset, reader.data_start)

    def test_closed_reader_rejects_lookup(self) -> None:
        database, _ = one_record_database("x")
        reader = Reader(database)
        reader.close()
        with self.assertRaises(ReaderClosedError):
            reader.get("0.0.0.0")

    def test_ipv6_in_ipv4_database_rejected(self) -> None:
        database, _ = one_record_database("x", ip_version=4)
        with Reader(database) as reader:
            with self.assertRaises(ValueError):
                reader.get("2001:db8::1")

    def test_missing_metadata_marker(self) -> None:
        database, _ = one_record_database("x")
        with self.assertRaises(Exception):
            Reader(database[:-10])


if __name__ == "__main__":
    unittest.main()
