from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SITE = Path("/home/hj/.local/lib/python3.12/site-packages")
if SITE.is_dir() and str(SITE) not in sys.path:
    sys.path.insert(0, str(SITE))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import blockprecond as bp
from blockprecond._native import block_update_2x2, kernel_available
from blockprecond.checkpoint import load_optimizer_checkpoint, save_optimizer_checkpoint
from blockprecond.layout import BlockLayout, contiguous_layout
from blockprecond.matrix import BlockPreconditioner
from blockprecond.runtime import ShardRecoveryError, ShardRuntime
from blockprecond.sparse import SparseBlockShard, collect_sparse_shards, dense_to_sparse_shards
from blockprecond.trajectory import (
    BlockQuadraticProblem,
    run_high_precision_oracle,
    run_package_trajectory,
    trace_max_abs_error,
)


class LayoutTests(unittest.TestCase):
    def test_partition_is_exact_and_fixed(self) -> None:
        layout = BlockLayout(n_params=17, block_size=4, node_count=3)
        layout.validate_partition()
        self.assertEqual(layout.block_sizes, (4, 4, 4, 4, 1))
        self.assertEqual(layout.starts, (0, 4, 8, 12, 16))
        self.assertEqual(layout.ends, (4, 8, 12, 16, 17))
        self.assertEqual(len(layout.owners), 5)
        self.assertEqual(
            sum(len(layout.node_block_ids(node)) for node in layout.node_ids), 5
        )

    def test_contiguous_node_intervals_cover_blocks(self) -> None:
        layout = contiguous_layout(128, node_count=4, block_size=2)
        intervals = [layout.node_interval(node) for node in layout.node_ids]
        self.assertEqual(intervals[0], (0, 32))
        self.assertEqual(intervals[-1], (96, 128))
        self.assertEqual(layout.node_block_ids("node-1")[0], 16)


class MatrixKernelTests(unittest.TestCase):
    def test_packed_state_meets_one_point_five_parameter_ratio(self) -> None:
        layout = contiguous_layout(2048, node_count=4)
        matrix = BlockPreconditioner(layout)
        self.assertEqual(matrix.state_elements, 3 * layout.num_blocks)
        self.assertAlmostEqual(matrix.state_ratio, 1.5)

    def test_native_kernel_matches_dense_solve_and_numpy_path(self) -> None:
        rng = np.random.default_rng(11)
        blocks = 128
        packed = np.empty((blocks, 3))
        packed[:, 0] = rng.uniform(0.8, 2.5, blocks)
        packed[:, 2] = rng.uniform(0.8, 2.5, blocks)
        packed[:, 1] = rng.uniform(-0.4, 0.4, blocks) * np.minimum(
            packed[:, 0], packed[:, 2]
        )
        gradient = rng.normal(size=2 * blocks)
        expected = np.empty(2 * blocks)
        for block in range(blocks):
            matrix = np.array(
                [
                    [packed[block, 0], packed[block, 1]],
                    [packed[block, 1], packed[block, 2]],
                ]
            )
            expected[2 * block : 2 * block + 2] = np.linalg.solve(
                matrix, -gradient[2 * block : 2 * block + 2]
            )

        numpy_direction = np.empty(2 * blocks)
        numpy_parameters = np.zeros(2 * blocks)
        BlockPreconditioner._numpy_update_2x2(
            BlockPreconditioner(contiguous_layout(2 * blocks)),
            packed,
            gradient,
            numpy_parameters,
            1.0,
            numpy_direction,
        )
        np.testing.assert_allclose(numpy_direction, expected, rtol=1e-12, atol=1e-12)

        if kernel_available():
            native_direction = np.empty(2 * blocks)
            native_parameters = np.zeros(2 * blocks)
            block_update_2x2(packed, gradient, native_parameters, 1.0, native_direction)
            np.testing.assert_allclose(native_direction, expected, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(
                native_parameters, expected, rtol=1e-12, atol=1e-12
            )

    def test_zero_block_uses_identity_and_does_not_shift_neighbors(self) -> None:
        layout = contiguous_layout(8, node_count=2)
        packed = np.array(
            [
                [2.0, 0.2, 3.0],
                [0.0, 0.0, 0.0],
                [4.0, -0.1, 2.0],
                [1.0, 0.0, 1.0],
            ]
        )
        matrix = BlockPreconditioner(layout, packed=packed)
        self.assertEqual(matrix.zero_block_ids, (1,))
        gradient = np.array([1.0, 2.0, 7.0, 5.0, 3.0, 4.0, 1.0, -1.0])
        direction = np.empty(8)
        parameters = np.zeros(8)
        matrix.apply_update(parameters, gradient, 1.0, direction, use_native=False)
        np.testing.assert_allclose(direction[2:4], [-7.0, -5.0])
        self.assertFalse(np.any(np.isnan(direction)))


class SparseShardTests(unittest.TestCase):
    def test_scatter_uses_block_intervals_and_rejects_bad_index(self) -> None:
        layout = contiguous_layout(12, node_count=3, block_size=2)
        shard = SparseBlockShard.from_pairs(
            "node-1",
            [(2, [0], [0.25]), (3, [1], [-0.5])],
        )
        gradient = collect_sparse_shards(layout, [shard], check_ownership=True)
        expected = np.zeros(12)
        expected[4] = 0.25
        expected[7] = -0.5
        np.testing.assert_array_equal(gradient, expected)

        bad = SparseBlockShard.from_pairs("node-0", [(0, [2], [1.0])])
        with self.assertRaises(IndexError):
            collect_sparse_shards(layout, [bad], check_ownership=False)

    def test_shard_order_does_not_change_reduced_gradient(self) -> None:
        layout = contiguous_layout(32, node_count=4)
        rng = np.random.default_rng(3)
        dense = rng.normal(size=32)
        shards = dense_to_sparse_shards(layout, dense)
        forward = collect_sparse_shards(layout, shards)
        backward = collect_sparse_shards(layout, list(reversed(shards)))
        np.testing.assert_allclose(forward, dense)
        np.testing.assert_array_equal(forward, backward)


class TrajectoryAndRecoveryTests(unittest.TestCase):
    def test_500_step_trajectory_matches_long_double_reference(self) -> None:
        problem = BlockQuadraticProblem(
            n_params=512, horizon=500, seed=20261211, node_count=4, drift_step=250
        )
        oracle = run_high_precision_oracle(problem)
        central = run_package_trajectory(problem, sharded=False)
        sharded = run_package_trajectory(problem, sharded=True)

        central_error, central_step = trace_max_abs_error(central.parameters, oracle.parameters)
        shard_error, shard_step = trace_max_abs_error(sharded.parameters, oracle.parameters)
        self.assertLess(central_error, 1e-5, msg=(central_error, central_step))
        self.assertLess(shard_error, 1e-5, msg=(shard_error, shard_step))
        self.assertLess(central_error, 1e-8)
        self.assertLess(shard_error, 1e-8)
        np.testing.assert_array_equal(central.alphas, oracle.alphas)

    def test_node_loss_recovery_preserves_trajectory_and_matrix(self) -> None:
        problem = BlockQuadraticProblem(
            n_params=256, horizon=240, seed=99, node_count=4, drift_step=120
        )
        healthy = run_package_trajectory(problem, sharded=True)
        failed = run_package_trajectory(
            problem, sharded=True, fault_step=80, fault_node="node-1"
        )
        self.assertEqual(len(failed.runtime.recovery_events), 1)
        event = failed.runtime.recovery_events[0]
        self.assertEqual(event.node_id, "node-1")
        self.assertEqual(event.step, 80)
        self.assertEqual(failed.runtime.reset_count, 0)
        self.assertEqual(healthy.runtime.all_checksum(), failed.runtime.all_checksum())
        np.testing.assert_array_equal(failed.parameters, healthy.parameters)
        np.testing.assert_array_equal(failed.directions, healthy.directions)

    def test_missing_journal_refuses_silent_reset(self) -> None:
        layout = contiguous_layout(64, node_count=2)
        preconditioner = BlockPreconditioner(layout)
        runtime = ShardRuntime(layout, preconditioner)
        runtime.fail_node("node-0")
        runtime.committed.clear()
        with self.assertRaises(ShardRecoveryError):
            runtime.recover_node("node-0", step=1)
        self.assertEqual(runtime.reset_count, 1)

    def test_checkpoint_roundtrip(self) -> None:
        problem = BlockQuadraticProblem(n_params=128, horizon=40, seed=5, node_count=4)
        first = run_package_trajectory(problem, sharded=True)
        with tempfile.TemporaryDirectory() as directory:
            save_optimizer_checkpoint(
                directory,
                parameters=first.optimizer.parameters,
                packed=first.optimizer.preconditioner.packed,
                layout=problem.layout,
                step=39,
                schedule={"learning_rate": problem.schedule.learning_rate},
            )
            restored = load_optimizer_checkpoint(directory)
            self.assertEqual(restored["metadata"]["step"], 39)
            np.testing.assert_array_equal(
                restored["parameters"], first.optimizer.parameters
            )
            np.testing.assert_array_equal(
                restored["packed"], first.optimizer.preconditioner.packed
            )
            json.loads(Path(directory, "checkpoint.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
