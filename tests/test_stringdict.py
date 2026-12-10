from __future__ import annotations

import ctypes
import random
import tempfile
import threading
import unittest
from array import array
from pathlib import Path

from stringdict import (
    BufferCapacityError,
    StringDictionary,
    UnknownTokenError,
)


class BasicMappingTests(unittest.TestCase):
    def test_same_string_has_one_id_and_duplicates_do_not_allocate(self) -> None:
        dictionary = StringDictionary(expected_tokens=16)

        self.assertEqual(dictionary.add("alpha"), 1)
        self.assertEqual(dictionary.add("beta"), 2)
        self.assertEqual(dictionary.add("alpha"), 1)
        self.assertEqual(dictionary.encode_one("beta"), 2)
        self.assertEqual(dictionary.encode(["alpha", "gamma", "alpha"]), [1, 3, 1])
        self.assertEqual(len(dictionary), 3)

        self.assertEqual(dictionary.decode(1), "alpha")
        self.assertEqual(dictionary.decode(1), "alpha")
        self.assertEqual(dictionary.decode(2), "beta")
        self.assertEqual(dictionary.decode_many([3, 1, 3]), ["gamma", "alpha", "gamma"])
        dictionary.close()

    def test_str_and_utf8_bytes_are_the_same_content(self) -> None:
        dictionary = StringDictionary()
        text = "token-é-😀"
        identifier = dictionary.add(text)

        self.assertEqual(dictionary.add(text.encode("utf-8")), identifier)
        self.assertEqual(dictionary.decode_bytes(identifier), text.encode("utf-8"))
        self.assertEqual(dictionary.record_info(identifier).text, text)
        dictionary.close()

    def test_empty_token_is_supported(self) -> None:
        dictionary = StringDictionary()
        self.assertEqual(dictionary.add(""), 1)
        self.assertEqual(dictionary.add(b""), 1)
        self.assertEqual(dictionary.decode(1), "")
        self.assertEqual(dictionary.decode_bytes(1), b"")
        dictionary.close()

    def test_lookup_defaults_and_membership_use_active_records(self) -> None:
        dictionary = StringDictionary()
        dictionary.add("present")

        self.assertEqual(dictionary.get_id("present"), 1)
        self.assertIsNone(dictionary.get_id("missing"))
        self.assertEqual(dictionary.get_id("missing", default=99), 99)
        self.assertIn("present", dictionary)
        self.assertNotIn("missing", dictionary)
        self.assertFalse(dictionary.__contains__(123))
        dictionary.close()


class VersionAndPersistenceTests(unittest.TestCase):
    def test_delete_readd_reuses_id_and_advances_version(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dictionary.sdd"
            dictionary = StringDictionary(path=path)
            original_id = dictionary.add("deprecated-token")

            info = dictionary.record_info(original_id)
            self.assertEqual((info.version, info.active), (1, True))

            self.assertTrue(dictionary.delete("deprecated-token"))
            deleted = dictionary.record_info(original_id)
            self.assertEqual((deleted.version, deleted.active), (2, False))
            self.assertEqual(dictionary.decode(original_id), "deprecated-token")
            self.assertFalse(dictionary.delete("deprecated-token"))
            self.assertIsNone(dictionary.active_id("deprecated-token"))
            self.assertEqual(dictionary.get_id("deprecated-token"), original_id)

            self.assertEqual(dictionary.add("deprecated-token"), original_id)
            readded = dictionary.record_info(original_id)
            self.assertEqual((readded.version, readded.active), (3, True))
            self.assertEqual(dictionary.add("deprecated-token"), original_id)
            self.assertEqual(dictionary.record_info(original_id).version, 3)

            other_id = dictionary.add("other-token")
            self.assertEqual(other_id, original_id + 1)
            dictionary.save()
            dictionary.close()

            restored = StringDictionary.load(path)
            self.assertEqual(restored.decode(original_id), "deprecated-token")
            restored_info = restored.record_info(original_id)
            self.assertEqual((restored_info.version, restored_info.active), (3, True))
            self.assertEqual(restored.decode(other_id), "other-token")
            self.assertEqual(restored.add("deprecated-token"), original_id)
            self.assertEqual(restored.record_info(original_id).version, 3)
            restored.close()

            constructor_loaded = StringDictionary(path=path)
            self.assertEqual(constructor_loaded.decode(original_id), "deprecated-token")
            constructor_loaded.close()

    def test_empty_snapshot_can_be_saved_and_loaded(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "empty.sdd"
            empty = StringDictionary()
            empty.save(path)
            empty.close()

            restored = StringDictionary.load(path)
            self.assertEqual(len(restored), 0)
            self.assertEqual(restored.encode_bytes(b"", create=True).count, 0)
            self.assertEqual(restored.add("first"), 1)
            restored.save()
            restored.close()

            again = StringDictionary.load(path)
            self.assertEqual(again.decode(1), "first")
            again.close()

    def test_tombstone_survives_restart_and_readd_rules(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tombstone.sdd"
            dictionary = StringDictionary(path=path)
            identifier = dictionary.add("gone")
            self.assertTrue(dictionary.delete("gone"))
            dictionary.save()
            dictionary.close()

            restored = StringDictionary.load(path)
            self.assertFalse(restored.record_info(identifier).active)
            self.assertEqual(restored.decode(identifier), "gone")

            output = array("I", [0])
            with self.assertRaises(UnknownTokenError):
                restored.encode_into(b"gone", output, create=False)

            self.assertEqual(restored.encode_bytes(b"gone\n", create=True).as_array().tolist(), [identifier])
            self.assertEqual(restored.record_info(identifier).version, 3)
            restored.save()
            restored.close()

            final = StringDictionary.load(path)
            self.assertTrue(final.record_info(identifier).active)
            self.assertEqual(final.record_info(identifier).version, 3)
            final.close()


class StreamEncodingTests(unittest.TestCase):
    def test_newline_stream_roundtrip_and_order(self) -> None:
        dictionary = StringDictionary()
        data = b"alpha\nbeta\nalpha\ngamma"
        buffer = dictionary.encode_bytes(data)

        self.assertEqual(len(buffer), 4)
        self.assertEqual(buffer.as_array().tolist(), [1, 2, 1, 3])
        self.assertEqual(dictionary.decode_many(buffer.as_array()), ["alpha", "beta", "alpha", "gamma"])
        buffer.close()
        dictionary.close()

    def test_crlf_and_empty_segment_rules(self) -> None:
        dictionary = StringDictionary()
        self.assertEqual(
            dictionary.encode_bytes(b"a\r\nb\r\n").as_array().tolist(),
            [1, 2],
        )
        self.assertEqual(dictionary.decode(1), "a")
        self.assertEqual(dictionary.decode(2), "b")

        empty_dictionary = StringDictionary()
        empty_data = b"\n\na\n"
        self.assertEqual(empty_dictionary.count_stream_tokens(empty_data), 1)
        self.assertEqual(
            empty_dictionary.encode_bytes(empty_data, keep_empty=True).as_array().tolist(),
            [1, 1, 2, 1],
        )
        self.assertEqual(empty_dictionary.encode_bytes(empty_data).as_array().tolist(), [2])
        self.assertEqual(empty_dictionary.decode(1), "")
        self.assertEqual(empty_dictionary.decode(2), "a")
        empty_dictionary.close()
        dictionary.close()

    def test_encode_into_accepts_array_and_ctypes_and_repeats_stably(self) -> None:
        dictionary = StringDictionary()
        data = b"x\ny\nx\nz\n"
        dictionary.encode_bytes(data).close()

        output = array("I", [0]) * dictionary.count_stream_tokens(data)
        count, _ = dictionary.encode_into(data, output, create=False)
        self.assertEqual(count, 4)
        self.assertEqual(output.tolist(), [1, 2, 1, 3])

        second = array("I", [0]) * len(output)
        dictionary.encode_into(data, second, create=True)
        self.assertEqual(output, second)

        ctypes_output = (ctypes.c_uint32 * len(output))()
        count, checksum = dictionary.encode_into(
            data, ctypes_output, create=False, compute_checksum=True
        )
        self.assertEqual(count, 4)
        self.assertEqual(list(ctypes_output), output.tolist())
        self.assertIsInstance(checksum, int)
        dictionary.close()

    def test_array_width_is_validated_before_native_write(self) -> None:
        dictionary = StringDictionary()
        dictionary.add("abc")
        wrong_width = array("B", [0]) * 16
        with self.assertRaises(TypeError):
            dictionary.encode_into(b"abc", wrong_width, create=False)

        wrong_type = array("Q", [0]) * 4
        if array("Q").itemsize == 8:
            with self.assertRaises(TypeError):
                dictionary.encode_into(b"abc", wrong_type, create=False)
        dictionary.close()

    def test_capacity_error_reports_required_count(self) -> None:
        dictionary = StringDictionary()
        output = array("I", [0])
        with self.assertRaises(BufferCapacityError) as context:
            dictionary.encode_into(b"a\nb", output)
        self.assertEqual(context.exception.required_count, 2)
        dictionary.close()

    def test_lookup_only_rejects_unknown_token(self) -> None:
        dictionary = StringDictionary()
        dictionary.add("known")
        output = array("I", [0]) * 4
        with self.assertRaises(UnknownTokenError):
            dictionary.encode_into(b"known\nunknown", output, create=False)
        with self.assertRaises(UnknownTokenError):
            dictionary.encode_bytes(b"unknown", create=False)
        dictionary.close()

    def test_separator_must_be_one_byte(self) -> None:
        dictionary = StringDictionary()
        with self.assertRaises(ValueError):
            dictionary.encode_bytes(b"a,b", separator=",;")
        dictionary.close()


class RandomDifferentialTests(unittest.TestCase):
    def test_random_tokens_match_python_reference_and_survive_restart(self) -> None:
        rng = random.Random(50047)
        alphabet = "abcdefghijklmnopqrstuvwxyz0123456789-_.é😀"
        tokens: list[str] = []
        for _ in range(2000):
            length = rng.randrange(0, 40)
            tokens.append("".join(rng.choice(alphabet) for _ in range(length)))
        tokens.extend(["", "same", "same", ""])

        reference: dict[str, int] = {}
        expected_ids: list[int] = []
        for token in tokens:
            if token not in reference:
                reference[token] = len(reference) + 1
            expected_ids.append(reference[token])

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "random.sdd"
            dictionary = StringDictionary(expected_tokens=len(reference), path=path)
            self.assertEqual(dictionary.encode_many(tokens), expected_ids)

            stream = "\n".join(tokens).encode("utf-8")
            stream_ids = dictionary.encode_bytes(stream, keep_empty=True).as_array().tolist()
            self.assertEqual(stream_ids, expected_ids)

            for token, identifier in reference.items():
                self.assertEqual(dictionary.decode(identifier), token)
                self.assertEqual(dictionary.add(token), identifier)

            stats = dictionary.memory_stats()
            self.assertLess(stats["allocated_bytes"], max(1, len(stream) * 40))
            dictionary.save()
            dictionary.close()

            restored = StringDictionary.load(path)
            self.assertEqual(restored.encode_many(tokens), expected_ids)
            for token, identifier in reference.items():
                self.assertEqual(restored.decode(identifier), token)
            restored.close()


class ThreadingTests(unittest.TestCase):
    def test_concurrent_adds_keep_unique_ids_stable(self) -> None:
        dictionary = StringDictionary(expected_tokens=2048)
        errors: list[BaseException] = []

        def worker(worker_id: int) -> None:
            try:
                for index in range(200):
                    token = f"worker-{worker_id:02d}-token-{index:04d}"
                    first = dictionary.add(token)
                    second = dictionary.add(token)
                    self.assertEqual(first, second)
            except BaseException as exc:  # pragma: no cover - recorded for assertion
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(worker_id,)) for worker_id in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        self.assertEqual(errors, [])
        self.assertEqual(len(dictionary), 1600)
        for worker_id in range(8):
            for index in range(200):
                token = f"worker-{worker_id:02d}-token-{index:04d}"
                identifier = dictionary.get_id(token)
                self.assertIsNotNone(identifier)
                self.assertEqual(dictionary.decode(identifier), token)
        dictionary.close()


if __name__ == "__main__":
    unittest.main()
