from __future__ import annotations

import unittest

from sparse_embedding_bag import BagShard, SparseTable
from sparse_embedding_bag.hashing import default_slot_hash
from sparse_embedding_bag.native_backend import native_available, process_shard_native
from sparse_embedding_bag.workers import run_shard


@unittest.skipUnless(native_available(), "compiled native kernel is unavailable")
class NativeKernelParityTests(unittest.TestCase):
    def test_native_and_python_shard_results_match(self) -> None:
        dim = 5
        ids = [101, 101, 202, -1, 303, 202, 77, 101]
        offsets = [0, 3, 8]
        grad_output = [
            [0.4 * d + 0.1 * b for d in range(dim)]
            for b in range(2)
        ]
        shard = BagShard(
            ids,
            offsets,
            grad_output,
            dim,
            bag_indices=[0, 1],
            mode="mean",
            name="native-parity",
        )
        observed = [101, 202, 303, 77]

        native_table = SparseTable(dim=dim, dtype="d", initial_capacity=32)
        python_table = SparseTable(
            dim=dim,
            dtype="d",
            initial_capacity=32,
            slot_hasher=lambda feature_id, capacity: default_slot_hash(
                feature_id, capacity, 0
            ),
        )
        for table in (native_table, python_table):
            for feature_id in observed:
                row, _ = table.insert(feature_id)
                table.set_row_values(
                    row,
                    [(feature_id + 1) * 0.01 + dimension * 0.003 for dimension in range(dim)],
                )

        native_outputs, native_ids, native_counts, native_rows, native_grads = (
            process_shard_native(shard, native_table)
        )
        python_result = run_shard(shard, python_table)

        self.assertEqual(list(native_ids), list(python_result.coalescer.ids))
        self.assertEqual(list(native_counts), list(python_result.coalescer.counts))
        self.assertEqual(list(native_rows), python_result.coalescer.table_rows)
        self.assertEqual(list(native_outputs), list(python_result.outputs))
        self.assertEqual(list(native_grads), list(python_result.coalescer.grads))


if __name__ == "__main__":
    unittest.main(verbosity=2)
