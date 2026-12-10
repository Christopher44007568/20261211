import unittest

import numpy as np

from advbind.identity import deterministic_signs
from advbind.plan import make_shard_plan, validate_partition


class IdentityPlanTests(unittest.TestCase):
    def test_deterministic_signs_are_identity_bound_and_topology_independent(self):
        ids = np.array([3, 7, 0, 11], dtype=np.int64)
        first = deterministic_signs(20261211, 2, ids, 8, domain=2)
        second = deterministic_signs(20261211, 2, ids.copy(), 8, domain=2)
        worker_a = deterministic_signs(20261211, 2, ids, 8, domain=2)
        worker_b = deterministic_signs(20261211, 2, ids, 8, domain=2)

        np.testing.assert_array_equal(first, second)
        np.testing.assert_array_equal(worker_a, worker_b)
        self.assertEqual(first.shape, (4, 8))
        self.assertTrue(set(np.unique(first)).issubset({-1.0, 1.0}))

        changed_step = deterministic_signs(20261211, 3, ids, 8, domain=2)
        self.assertFalse(np.array_equal(first, changed_step))

    def test_shard_partition_is_complete_and_permutation_independent_of_worker_count(self):
        sample_count = 24
        plans = {
            workers: make_shard_plan(sample_count, workers, step=3, seed=123)
            for workers in (2, 4, 8)
        }

        reference_permutation = plans[2].permutation
        for workers, plan in plans.items():
            validate_partition(plan, sample_count)
            np.testing.assert_array_equal(plan.permutation, reference_permutation)
            owner = plan.owner_map()
            self.assertEqual(owner.shape, (sample_count,))
            for shard in plan.shards:
                for sample_id in shard.sample_ids:
                    self.assertEqual(int(owner[sample_id]), shard.rank)

        sizes = [shard.size for shard in plans[8].shards]
        self.assertEqual(sizes, [3, 3, 3, 3, 3, 3, 3, 3])

    def test_resharding_changes_order_between_steps(self):
        first = make_shard_plan(64, 4, step=0, seed=99).permutation
        second = make_shard_plan(64, 4, step=1, seed=99).permutation
        self.assertFalse(np.array_equal(first, second))


if __name__ == "__main__":
    unittest.main()
