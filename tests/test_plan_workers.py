import unittest

from mw_lp_matmul import (
    InlineWorkerPool,
    ThreadWorkerPool,
    contiguous_plan,
    create_worker_pool,
    validate_order,
)


class PlanAndWorkerTests(unittest.TestCase):
    def test_balanced_contiguous_partition_covers_odd_tail(self):
        plan = contiguous_plan(137, 8)
        self.assertEqual([shard.size for shard in plan.shards], [18, 17, 17, 17, 17, 17, 17, 17])
        self.assertEqual([shard.start for shard in plan.shards], [0, 18, 35, 52, 69, 86, 103, 120])
        self.assertEqual(plan.shards[-1].end, 137)

    def test_empty_dimension_and_more_workers_than_rows(self):
        empty_plan = contiguous_plan(0, 4)
        self.assertEqual([shard.size for shard in empty_plan.shards], [0, 0, 0, 0])
        self.assertTrue(all(shard.start == shard.end == 0 for shard in empty_plan.shards))

        sparse_plan = contiguous_plan(3, 8)
        self.assertEqual([shard.size for shard in sparse_plan.shards], [1, 1, 1, 0, 0, 0, 0, 0])
        self.assertEqual(sparse_plan.shards[3].start, 3)
        self.assertEqual(sparse_plan.shards[3].end, 3)

    def test_order_validation_accepts_permutations(self):
        self.assertEqual(validate_order((3, 0, 2, 1), 4), (3, 0, 2, 1))
        with self.assertRaises(ValueError):
            validate_order((0, 1, 1, 2), 4)
        with self.assertRaises(ValueError):
            validate_order((0, 1, 2), 4)

    def test_inline_and_thread_pools_preserve_order(self):
        items = list(range(20))
        inline = InlineWorkerPool(4)
        threaded = ThreadWorkerPool(4)
        try:
            self.assertEqual(inline.map(lambda value: value * value, items), [v * v for v in items])
            self.assertEqual(threaded.map(lambda value: value * value, items), [v * v for v in items])
        finally:
            threaded.close()

    def test_create_pool_normalizes_single_worker(self):
        pool = create_worker_pool(1, backend="thread")
        self.assertIsInstance(pool, InlineWorkerPool)
        pool.close()


if __name__ == "__main__":
    unittest.main()
