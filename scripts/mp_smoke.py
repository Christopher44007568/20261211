"""Manual smoke check for the real multi-process cluster (run as a file)."""

import os
import tempfile

from gradnoise.distributed import DistributedCluster
from gradnoise.ledger import NoiseLedger
from gradnoise.model import SyntheticData


def main() -> None:
    data = SyntheticData(num_samples=30, dimension=6, seed=23)
    with tempfile.TemporaryDirectory() as tmp:
        ledger = NoiseLedger(os.path.join(tmp, "ledger.json"))
        cluster = DistributedCluster(
            data, 3, seed=99, ledger=ledger, noise_sigma=0.02
        )
        cluster.start_all()
        trajectory = cluster.run(4)
        before_reconnect = dict(ledger.snapshot())
        cluster.simulate_reconnect(1)
        trajectory = cluster.run(2)
        cluster.shutdown()
        reference = cluster.as_in_process_equivalent().run(6)
        max_diff = max(
            abs(a - b)
            for row_a, row_b in zip(trajectory, reference)
            for a, b in zip(row_a, row_b)
        )
        print("ledger before reconnect:", before_reconnect)
        print("ledger after reconnect: ", ledger.snapshot())
        print("mp equals in-process:", trajectory == reference)
        print("max abs diff:", max_diff)


if __name__ == "__main__":
    main()
