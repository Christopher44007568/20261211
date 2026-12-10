"""Contract tests for the explicit < 1e-6 reproducibility requirement."""

import os
import tempfile
import unittest

from gradnoise.distributed import DistributedCluster
from gradnoise.engine import ParameterServer
from gradnoise.ledger import NoiseLedger
from gradnoise.model import SyntheticData

TOLERANCE = 1e-6


def max_abs_diff(left, right):
    return max(
        abs(a - b)
        for row_a, row_b in zip(left, right)
        for a, b in zip(row_a, row_b)
    )


class TestReproducibilityContract(unittest.TestCase):
    def test_independent_runs_within_tolerance(self):
        data = SyntheticData(120, dimension=20, seed=31)
        first = ParameterServer(data, 4, seed=2024, noise_sigma=0.02).run(12)
        second = ParameterServer(
            SyntheticData(120, 20, seed=31), 4, seed=2024, noise_sigma=0.02
        ).run(12)
        self.assertLess(max_abs_diff(first, second), TOLERANCE)
        # In-process addressing is in fact bit-identical.
        self.assertEqual(first, second)

    def test_restarted_run_within_tolerance(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = os.path.join(tmp, "ckpt.json")
            ledger = os.path.join(tmp, "ledger.json")
            uninterrupted = ParameterServer(
                SyntheticData(120, 20, seed=31),
                4,
                seed=2024,
                noise_sigma=0.02,
            ).run(12)
            server = ParameterServer(
                SyntheticData(120, 20, seed=31),
                4,
                seed=2024,
                noise_sigma=0.02,
                ledger_path=ledger,
                checkpoint_path=ckpt,
            )
            server.run(5)
            server = ParameterServer.from_checkpoint(
                ckpt,
                SyntheticData(120, 20, seed=31),
                ledger_path=ledger,
                checkpoint_path=ckpt,
            )
            restarted = server.run(7)
        self.assertLess(max_abs_diff(restarted, uninterrupted), TOLERANCE)

    def test_multiprocess_run_within_tolerance(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = SyntheticData(60, dimension=12, seed=31)
            cluster = DistributedCluster(
                data,
                3,
                seed=2024,
                ledger=NoiseLedger(os.path.join(tmp, "ledger.json")),
                noise_sigma=0.02,
            )
            cluster.start_all()
            try:
                trajectory = cluster.run(6)
            finally:
                cluster.shutdown()
            reference = cluster.as_in_process_equivalent().run(6)
        self.assertLess(max_abs_diff(trajectory, reference), TOLERANCE)


if __name__ == "__main__":
    unittest.main()
