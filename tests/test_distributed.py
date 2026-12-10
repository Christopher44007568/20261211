import os
import tempfile
import unittest

from gradnoise.distributed import DistributedCluster
from gradnoise.ledger import LedgerError, NoiseLedger
from gradnoise.model import SyntheticData


def max_abs_diff(left, right):
    return max(
        abs(a - b)
        for row_a, row_b in zip(left, right)
        for a, b in zip(row_a, row_b)
    )


class TestDistributedCluster(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.ledger_path = os.path.join(self.tmp.name, "ledger.json")
        self.data = SyntheticData(num_samples=30, dimension=6, seed=23)

    def tearDown(self):
        self.tmp.cleanup()

    def test_multiprocess_matches_in_process_under_tolerance(self):
        ledger = NoiseLedger(self.ledger_path)
        cluster = DistributedCluster(
            self.data, 3, seed=99, ledger=ledger, noise_sigma=0.02
        )
        cluster.start_all()
        try:
            trajectory = cluster.run(5)
        finally:
            cluster.shutdown()
        reference = cluster.as_in_process_equivalent().run(5)
        self.assertLess(max_abs_diff(trajectory, reference), 1e-12)

    def test_reconnect_does_not_replay_noise(self):
        ledger = NoiseLedger(self.ledger_path)
        cluster = DistributedCluster(
            self.data, 2, seed=13, ledger=ledger, noise_sigma=0.03
        )
        cluster.start_all()
        try:
            cluster.run(3)
            mark = ledger.high_water(1)
            cluster.simulate_reconnect(1)
            resumed = cluster.run(2)
            self.assertGreater(ledger.high_water(1), mark)
        finally:
            cluster.shutdown()
        # A fresh run with the same config reproduces the post-reconnect path.
        fresh_ledger = NoiseLedger(
            os.path.join(self.tmp.name, "fresh.json")
        )
        fresh = DistributedCluster(
            SyntheticData(30, 6, seed=23),
            2,
            seed=13,
            ledger=fresh_ledger,
            noise_sigma=0.03,
        )
        fresh.start_all()
        try:
            reference = fresh.run(5)
        finally:
            fresh.shutdown()
        self.assertLess(max_abs_diff(resumed, reference), 1e-12)
        # Replaying an already consumed counter is impossible via the ledger.
        with self.assertRaises(LedgerError):
            ledger.consume(1, mark)


if __name__ == "__main__":
    unittest.main()
