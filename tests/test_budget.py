from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from parameter_version_ledger import (  # noqa: E402
    FullPrecisionReplica,
    MixedPrecisionCoordinator,
    Update,
    maximum_absolute_error,
)


class BudgetTest(unittest.TestCase):
    def test_large_state_remains_inside_replica_budgets_after_rollback(self) -> None:
        dimensions = 1_000_000
        coordinator = MixedPrecisionCoordinator(dimensions, ["worker-a"], scale=0.01)
        worker = coordinator.make_worker("worker-a")
        reference = FullPrecisionReplica(dimensions)
        history = []

        for step in range(300):
            update = Update(f"operation-{step}", {step % dimensions: 0.01 * ((step % 7) + 1)})
            result = coordinator.commit(worker.plan(f"commit-{step}", update))
            self.assertTrue(result.accepted)
            reference.apply(update)
            history.append(update)

        self.assertEqual(coordinator.master_state_hash, reference.state_hash)
        self.assertLess(maximum_absolute_error(coordinator.master_values, reference.values), 1e-6)
        self.assertLessEqual(coordinator.state_resource_ratio(), 1.2)
        self.assertLessEqual(coordinator.processing_ratio(), 1.5)
        self.assertLess(
            coordinator.total_state_bytes(),
            coordinator.full_precision_state_bytes() * 1.2,
        )
        self.assertEqual(worker.values.buffer_info()[0], coordinator.low_precision_values.buffer_info()[0])

        coordinator.rollback(127, history)
        rolled_reference = FullPrecisionReplica(dimensions)
        for update in history[:127]:
            rolled_reference.apply(update)

        self.assertEqual(coordinator.master_state_hash, rolled_reference.state_hash)
        self.assertTrue(coordinator.ledger.audit_chain_is_valid())


if __name__ == "__main__":
    unittest.main()
