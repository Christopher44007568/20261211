import unittest

import torch
import torch.nn.functional as F

from advbind.model import build_model, make_dataset, initial_model_state
from advbind.trainer import TrainingConfig, TrainingEngine, run_training
from advbind.worker import ShardTask, run_shard_task


class WorkerAndTrainerTests(unittest.TestCase):
    def test_repeated_worker_task_clears_previous_gradients(self):
        spec_config = TrainingConfig(
            sample_count=8,
            input_dim=6,
            hidden_dim=8,
            num_classes=3,
            workers=1,
            microbatch_size=4,
            algorithm="normal",
        )
        spec = spec_config.model_spec()
        x, y = make_dataset(8, spec, seed=123)
        state = initial_model_state(spec)
        sample_ids = torch.arange(8, dtype=torch.long).numpy()
        task = ShardTask(
            task_id="repeat-gradient-test",
            step=0,
            rank=0,
            worker_count=1,
            plan_id="test-plan",
            seed=123,
            epsilon=0.03,
            microbatch_size=4,
            algorithm="normal",
            spec=spec,
            model_state=state,
            sample_ids=sample_ids,
            x=x,
            y=y,
            delta=None,
            generate_next_delta=False,
        )
        first = run_shard_task(task)
        second = run_shard_task(task)
        self.assertEqual(len(first.gradients), len(second.gradients))
        for first_gradient, second_gradient in zip(first.gradients, second.gradients):
            torch.testing.assert_close(first_gradient, second_gradient, atol=1e-12, rtol=0)

    def test_inline_topologies_reproduce_small_trajectory(self):
        base = dict(
            seed=77,
            sample_count=16,
            input_dim=6,
            hidden_dim=10,
            num_classes=3,
            epsilon=0.03,
            steps=3,
            microbatch_size=4,
            learning_rate=0.01,
            algorithm="reuse_fgsm",
            dtype="float64",
            backend="inline",
        )
        run_w2 = run_training(TrainingConfig(**base, workers=2, run_id="unit-w2"))
        run_w4 = run_training(TrainingConfig(**base, workers=4, run_id="unit-w4"))
        repeated = run_training(TrainingConfig(**base, workers=2, run_id="unit-w2-repeat"))

        self.assertTrue(run_w2["binding_ok"])
        self.assertTrue(run_w4["binding_ok"])
        self.assertTrue(repeated["binding_ok"])
        torch.testing.assert_close(
            torch.tensor(run_w2["final_parameters"]),
            torch.tensor(repeated["final_parameters"]),
            atol=0.0,
            rtol=0.0,
        )
        self.assertLess(
            max(
                abs(a - b)
                for a, b in zip(run_w2["final_parameters"], run_w4["final_parameters"])
            ),
            1e-10,
        )
        for step_w2, step_w4 in zip(run_w2["steps"], run_w4["steps"]):
            self.assertLess(
                max(
                    abs(a - b)
                    for a, b in zip(step_w2["clean_losses"], step_w4["clean_losses"])
                ),
                1e-12,
            )

    def test_normal_sharded_step_matches_full_batch_sum_sgd(self):
        torch.set_num_threads(1)
        config = TrainingConfig(
            seed=31337,
            sample_count=12,
            input_dim=5,
            hidden_dim=7,
            num_classes=3,
            epsilon=0.03,
            steps=1,
            workers=2,
            microbatch_size=4,
            learning_rate=0.01,
            algorithm="normal",
            dtype="float64",
            backend="inline",
            run_id="unit-full-batch-oracle",
        )
        spec = config.model_spec()
        x, y = make_dataset(config.sample_count, spec, seed=config.seed)
        initial_state = initial_model_state(spec)

        engine = TrainingEngine(config, dataset=(x, y), keep_history=True)
        with engine:
            engine.run_step()

        oracle = build_model(spec)
        oracle.load_state_dict(initial_state)
        oracle_loss = F.cross_entropy(oracle(x), y, reduction="sum")
        oracle_loss.backward()

        for (name, updated), oracle_parameter in zip(engine.state.items(), oracle.parameters()):
            expected = (
                initial_state[name]
                - (config.learning_rate / config.sample_count) * oracle_parameter.grad
            )
            torch.testing.assert_close(updated, expected, atol=1e-10, rtol=1e-10)


if __name__ == "__main__":
    unittest.main()
