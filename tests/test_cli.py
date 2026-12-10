from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(__file__))

from fixtures import one_record_database

from mmdbreader.cli import main


class CliTests(unittest.TestCase):
    def _database(self, directory: str) -> str:
        data, _ = one_record_database({"city": "Boxford"})
        path = os.path.join(directory, "test.mmdb")
        with open(path, "wb") as handle:
            handle.write(data)
        return path

    def test_inspect_and_lookup_json(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = self._database(directory)
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertEqual(main(["inspect", path, "--json"]), 0)
            payload = json.loads(output.getvalue())
            self.assertEqual(payload["metadata"]["record_size"], 24)

            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertEqual(main(["lookup", path, "0.0.0.0", "--json"]), 0)
            payload = json.loads(output.getvalue())
            self.assertEqual(payload["record"], {"city": "Boxford"})
            self.assertEqual(payload["prefix_len"], 1)

    def test_trace_and_bench(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = self._database(directory)
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                code = main(["lookup", path, "0.0.0.0", "--trace", "--json"])
            self.assertEqual(code, 0)
            payload = json.loads(output.getvalue())
            self.assertEqual(len(payload["path"]), 1)
            self.assertEqual(payload["path"][0]["record_offset"], 0)

            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                code = main(
                    [
                        "bench",
                        path,
                        "--addresses",
                        "0.0.0.0",
                        "--iterations",
                        "1000",
                        "--skip-memory-gate",
                        "--json",
                    ]
                )
            payload = json.loads(output.getvalue())
            self.assertIn(code, (0, 2))
            self.assertIsInstance(payload["p99_us"], (int, float))
            self.assertEqual(payload["addresses"], ["0.0.0.0"])

    def test_missing_file_returns_one(self) -> None:
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(main(["inspect", "/does/not/exist.mmdb"]), 1)


if __name__ == "__main__":
    unittest.main()
