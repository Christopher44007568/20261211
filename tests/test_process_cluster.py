from __future__ import annotations

import unittest

from gradient_codec.cluster import run_process_cluster


class ProcessClusterTests(unittest.TestCase):
    def test_fork_workers_return_valid_frames(self) -> None:
        result = run_process_cluster(
            parameter_count=128,
            worker_count=4,
            steps=6,
            reconcile_every=3,
        )
        self.assertTrue(result.passed, result)
        self.assertEqual(result.packet_count, 24)
        self.assertEqual(result.validated_main_frames, 24)
        # Steps 3 and 6 are reconciliation boundaries for every worker.
        self.assertEqual(result.correction_frame_count, 8)
        self.assertEqual(result.errors, ())


if __name__ == "__main__":
    unittest.main()
