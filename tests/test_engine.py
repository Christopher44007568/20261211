import os
import tempfile
import unittest

from gradnoise.engine import ParameterServer, run_noiseless_baseline
from gradnoise.ledger import LedgerError
from gradnoise.model import LinearModel, SyntheticData, mini_batch_gradient


def make_data():
    return SyntheticData(num_samples=48, dimension=6, seed=23)


def max_abs_diff(left, right):
    return max(
        abs(a - b)
        for row_a, row_b in zip(left, right)
        for a, b in zip(row_a, row_b)
    )


class TestReproducibility(unittest.TestCase):
    def test_identical_runs_bit_equal(self):
        data = make_data()
        first = ParameterServer(data, 3, seed=99, noise_sigma=0.02).run(8)
        second = ParameterServer(
            SyntheticData(48, 6, seed=23), 3, seed=99, noise_sigma=0.02
        ).run(8)
        self.assertEqual(first, second)

    def test_repeated_restarts_match_uninterrupted(self):
        data = make_data()
        uninterrupted = ParameterServer(data, 2, seed=5, noise_sigma=0.03).run(6)

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = os.path.join(tmp, "ckpt.json")
            ledger = os.path.join(tmp, "ledger.json")
            server = ParameterServer(
                make_data(),
                2,
                seed=5,
                noise_sigma=0.03,
                ledger_path=ledger,
                checkpoint_path=ckpt,
            )
            server.run(2)
            server = ParameterServer.from_checkpoint(
                ckpt, make_data(), ledger_path=ledger, checkpoint_path=ckpt
            )
            server.run(2)
            server = ParameterServer.from_checkpoint(
                ckpt, make_data(), ledger_path=ledger, checkpoint_path=ckpt
            )
            restarted = server.run(2)
        self.assertEqual(restarted, uninterrupted)
        self.assertEqual(max_abs_diff(restarted, uninterrupted), 0.0)

    def test_scheduling_order_does_not_change_trajectory(self):
        data = make_data()
        reference = ParameterServer(data, 4, seed=17, noise_sigma=0.02).run(5)
        # Reconstruct the same rounds but evaluate worker gradients in a
        # permuted order; fixed stream addressing must keep outputs identical.
        server = ParameterServer(make_data(), 4, seed=17, noise_sigma=0.02)
        for _ in range(5):
            aggregate = [0.0] * server.model.dimension
            order = [2, 0, 3, 1]
            gradients = {}
            for worker_id in order:
                gradients[worker_id] = server._worker_gradient(
                    server.workers[worker_id]
                )
            for worker_id in range(4):
                for coordinate, value in enumerate(gradients[worker_id]):
                    aggregate[coordinate] += value
            for coordinate in range(server.model.dimension):
                server.model.weights[coordinate] -= (
                    server.learning_rate * aggregate[coordinate] / 4
                )
            server.round_index += 1
            server.trajectory.append(list(server.model.weights))
        self.assertEqual(server.trajectory, reference)

    def test_downstream_minibatch_gradients_reproduce(self):
        data = make_data()
        server = ParameterServer(data, 3, seed=8, noise_sigma=0.02)
        server.run(4)
        weights = list(server.model.weights)
        indices = data.shard(1, 3)
        gradient_a = mini_batch_gradient(LinearModel(data.dimension, weights), data, indices)
        gradient_b = mini_batch_gradient(
            LinearModel(data.dimension, list(weights)), data, list(indices)
        )
        self.assertEqual(gradient_a, gradient_b)


class TestReconnectAndZeroGradient(unittest.TestCase):
    def test_reconnect_never_replays_noise(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger_path = os.path.join(tmp, "ledger.json")
            server = ParameterServer(
                make_data(),
                2,
                seed=4,
                noise_sigma=0.02,
                ledger_path=ledger_path,
            )
            server.run_round()
            mark = server.ledger.high_water(0)
            rebuilt = server.reconnect_worker(0)
            self.assertEqual(rebuilt.counter, mark)
            # The resumed stream continues exactly where the old one stopped.
            continued = rebuilt.injector.stream.take(10)
            fresh = type(rebuilt.injector.stream)(
                4, 0, rebuilt.injector.stream.block_size, mark
            ).take(10)
            self.assertEqual(continued, fresh)
            with self.assertRaises(LedgerError):
                server.ledger.consume(0, mark)

    def test_zero_gradient_round_still_injects_noise(self):
        data = SyntheticData(12, dimension=3, seed=3, label_noise=0.0)
        # Start exactly at the noiseless optimum so every residual and hence
        # every mini-batch gradient is identically zero.
        server = ParameterServer(
            data,
            2,
            seed=6,
            noise_sigma=0.05,
            initial_weights=list(data.true_weights),
        )
        zero = mini_batch_gradient(server.model, data, data.shard(0, 2))
        self.assertEqual(zero, [0.0] * server.model.dimension)
        weights_before = list(server.model.weights)
        server.run_round()
        self.assertNotEqual(server.model.weights, weights_before)
        # All dimensions still consumed a full round of draws per worker.
        self.assertEqual(
            server.ledger.snapshot(),
            {
                worker_id: server.model.dimension
                for worker_id in range(2)
            },
        )


class TestHeteroscedasticAndBudget(unittest.TestCase):
    def test_heteroscedastic_trajectory_reproducible(self):
        data = make_data()
        scale_fn = lambda worker, coordinate: 0.01 * (1 + coordinate)
        first = ParameterServer(data, 3, seed=12, scale_spec=scale_fn).run(6)
        second = ParameterServer(
            make_data(), 3, seed=12, scale_spec=scale_fn
        ).run(6)
        self.assertEqual(first, second)
        # Noise genuinely perturbs relative to the noiseless baseline.
        baseline = run_noiseless_baseline(data, 3, 6, 0.05)
        self.assertGreater(max_abs_diff(first, baseline), 1e-4)

    def test_noise_memory_ratio_within_ten_percent(self):
        for dimension in (10, 50, 100, 1000):
            data = SyntheticData(20, dimension, seed=1)
            for workers in (1, 4):
                server = ParameterServer(data, workers, seed=1)
                self.assertLessEqual(
                    server.noise_memory_ratio(),
                    0.10,
                    (dimension, workers),
                )

    def test_tiny_dimension_uses_hard_floor_of_one_float(self):
        data = SyntheticData(12, dimension=3, seed=1)
        server = ParameterServer(data, 2, seed=1)
        self.assertEqual(server.block_size, 1)
        self.assertEqual(
            server.additional_noise_memory_floats(),
            server.num_workers,
        )


if __name__ == "__main__":
    unittest.main()
