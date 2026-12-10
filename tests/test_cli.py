import contextlib
import io
import json
import unittest
from pathlib import Path

from hardbox.cli import main


class CliTests(unittest.TestCase):
    def test_example_runs_with_reference_parity(self) -> None:
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            status = main(
                [
                    str(Path("examples/batch.json")),
                    "--check-parity",
                    "--indent",
                    "0",
                ]
            )
        self.assertEqual(status, 0)
        payload = json.loads(output.getvalue())
        self.assertEqual(payload["selected_indices"], [0, 1, 2, 3])
        self.assertTrue(payload["selected"][0]["tiny_target"])
        self.assertEqual(payload["matches"][0]["candidate_index"], 0)


if __name__ == "__main__":
    unittest.main()
