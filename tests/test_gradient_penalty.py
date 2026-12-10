from __future__ import annotations

import os
import unittest

import torch

from gradient_penalty import (
    MLPCritic,
    gradient_penalty,
    make_shards,
    run_worker_gradient_penalty,
    stepwise_gradient_penalty,
)
from gradient_penalty.benchmark import max_relative_error


def set_threads() -> None:
    torch.set_num_threads(1)


class GradientPenaltyCorrectnessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        set_threads()
        torch.manual_seed(50004)

    def test_batched_fast_path_matches_stepwise_reference(self) -> None:
        batch_size = 24
        input_dim = 12
        model = MLPCritic(input_dim, (24, 24)).double()
        real = torch.randn(batch_size * 2, input_dim, dtype=torch.float64)
        real = real.view(batch_size, 2, input_dim)[:, 0, :]
        fake = torch.randn(batch_size, input_dim, dtype=torch.float64)
        alpha = torch.rand(batch_size, dtype=torch.float64)

        self.assertFalse(real.is_contiguous())
        fast = gradient_penalty(
            model,
            real,
            fake,
            alpha=alpha,
            chunk_size=5,
            precision=torch.float64,
        )
        reference = stepwise_gradient_penalty(
            model,
            real,
            fake,
            alpha=alpha,
            precision=torch.float64,
        )

        self.assertLess(max_relative_error(fast.penalty, reference.penalty), 1e-6)
        self.assertLess(
            max_relative_error(fast.input_gradients, reference.input_gradients),
            1e-6,
        )
        for actual, expected in zip(
            fast.parameter_gradients,
            reference.parameter_gradients,
        ):
            self.assertLess(max_relative_error(actual, expected), 1e-6)
        self.assertTrue(torch.isfinite(fast.input_gradients).all())
        self.assertTrue(all(torch.isfinite(g).all() for g in fast.parameter_gradients))

    def test_contiguous_and_strided_views_have_same_result(self) -> None:
        batch_size = 11
        input_dim = 7
        model = MLPCritic(input_dim, (12,)).double()
        source_real = torch.randn(input_dim, batch_size, dtype=torch.float64)
        strided_real = source_real.t()
        contiguous_real = strided_real.contiguous()
        fake = torch.randn(batch_size, input_dim, dtype=torch.float64)
        alpha = torch.rand(batch_size, dtype=torch.float64)

        contiguous_result = gradient_penalty(
            model,
            contiguous_real,
            fake,
            alpha=alpha,
            chunk_size=3,
            precision=torch.float64,
        )
        strided_result = gradient_penalty(
            model,
            strided_real,
            fake,
            alpha=alpha,
            chunk_size=3,
            precision=torch.float64,
        )
        self.assertFalse(strided_real.is_contiguous())
        self.assertLess(
            max_relative_error(strided_result.penalty, contiguous_result.penalty),
            1e-6,
        )

    def test_empty_batch_returns_zero_gradients(self) -> None:
        for shape, input_dim in [((0, 8), 8), ((0, 3, 4, 4), 48)]:
            model = MLPCritic(input_dim, (16,)).double()
            real = torch.empty(*shape, dtype=torch.float64)
            fake = torch.empty(*shape, dtype=torch.float64)
            result = gradient_penalty(model, real, fake, seed=7, chunk_size=4)

            self.assertEqual(float(result.penalty), 0.0)
            self.assertEqual(tuple(result.input_gradients.shape), shape)
            self.assertTrue(torch.count_nonzero(result.input_gradients) == 0)
            self.assertEqual(tuple(result.sample_ids.shape), (0,))
            self.assertEqual(len(result.parameter_gradients), len(list(model.parameters())))
            for gradient in result.parameter_gradients:
                self.assertEqual(gradient.shape, tuple(gradient.shape))
                self.assertTrue(torch.count_nonzero(gradient) == 0)
                self.assertTrue(torch.isfinite(gradient).all())

        worker_result = run_worker_gradient_penalty(
            MLPCritic(4, (8,)).double(),
            torch.empty(0, 4, dtype=torch.float64),
            torch.empty(0, 4, dtype=torch.float64),
            workers=2,
            seed=3,
        )
        self.assertEqual(float(worker_result.penalty), 0.0)
        self.assertEqual(worker_result.input_gradients.shape[0], 0)

    def test_half_parameters_are_promoted_without_changing_storage(self) -> None:
        batch_size = 16
        input_dim = 10
        half_model = MLPCritic(input_dim, (16, 16)).half()
        real_half = torch.randn(batch_size, input_dim, dtype=torch.float16)
        fake_half = torch.randn(batch_size, input_dim, dtype=torch.float16)
        alpha = torch.rand(batch_size, dtype=torch.float64)

        result = gradient_penalty(
            half_model,
            real_half,
            fake_half,
            alpha=alpha,
            precision="auto",
            chunk_size=4,
        )
        oracle = MLPCritic(input_dim, (16, 16)).double()
        oracle.load_state_dict(
            {name: value.double() for name, value in half_model.state_dict().items()}
        )
        reference = stepwise_gradient_penalty(
            oracle,
            real_half.double(),
            fake_half.double(),
            alpha=alpha,
            precision=torch.float64,
        )

        self.assertEqual(result.compute_dtype, torch.float64)
        self.assertLess(max_relative_error(result.penalty, reference.penalty), 1e-6)
        self.assertLess(
            max_relative_error(result.input_gradients, reference.input_gradients),
            1e-6,
        )
        for actual, expected in zip(
            result.parameter_gradients,
            reference.parameter_gradients,
        ):
            self.assertLess(max_relative_error(actual, expected), 1e-6)
        self.assertTrue(all(parameter.dtype == torch.float16 for parameter in half_model.parameters()))

    def test_tail_sizes_and_chunk_sizes_cover_every_sample_once(self) -> None:
        for batch_size in [1, 2, 3, 5, 7, 13, 31, 33]:
            model = MLPCritic(4, (8,)).double()
            real = torch.randn(batch_size, 4, dtype=torch.float64)
            fake = torch.randn(batch_size, 4, dtype=torch.float64)
            alpha = torch.rand(batch_size, dtype=torch.float64)
            reference = stepwise_gradient_penalty(
                model,
                real,
                fake,
                alpha=alpha,
                precision=torch.float64,
            )
            for chunk_size in [1, 2, 3, 5, 16]:
                result = gradient_penalty(
                    model,
                    real,
                    fake,
                    alpha=alpha,
                    chunk_size=chunk_size,
                    precision=torch.float64,
                )
                self.assertLess(
                    max_relative_error(result.penalty, reference.penalty),
                    1e-6,
                    msg=f"B={batch_size}, chunk={chunk_size}",
                )
                self.assertLess(
                    max_relative_error(result.input_gradients, reference.input_gradients),
                    1e-6,
                    msg=f"B={batch_size}, chunk={chunk_size}",
                )

    def test_small_gradients_are_not_clipped_or_discarded(self) -> None:
        model = MLPCritic(6, (8,)).double()
        with torch.no_grad():
            final_weight = model.network[-1].weight
            final_bias = model.network[-1].bias
            final_weight.mul_(1e-8)
            final_bias.mul_(1e-8)
        real = torch.randn(4, 6, dtype=torch.float64)
        fake = torch.randn(4, 6, dtype=torch.float64)
        alpha = torch.rand(4, dtype=torch.float64)

        result = gradient_penalty(
            model,
            real,
            fake,
            alpha=alpha,
            target=1.0,
            chunk_size=2,
            precision=torch.float64,
        )
        reference = stepwise_gradient_penalty(
            model,
            real,
            fake,
            alpha=alpha,
            target=1.0,
            precision=torch.float64,
        )
        self.assertGreater(float(result.input_gradients.abs().max()), 0.0)
        self.assertLess(
            max_relative_error(result.input_gradients, reference.input_gradients, epsilon=1e-30),
            1e-6,
        )
        self.assertLess(
            max_relative_error(result.penalty, reference.penalty, epsilon=1e-30),
            1e-6,
        )

    def test_parameter_gradients_match_central_finite_differences(self) -> None:
        batch_size = 4
        input_dim = 3
        model = MLPCritic(input_dim, (5,)).double()
        real = torch.randn(batch_size, input_dim, dtype=torch.float64)
        fake = torch.randn(batch_size, input_dim, dtype=torch.float64)
        alpha = torch.rand(batch_size, dtype=torch.float64)

        def standard_penalty() -> torch.Tensor:
            with torch.enable_grad():
                broadcast = alpha.view(batch_size, 1)
                interpolated = (
                    broadcast * real + (1.0 - broadcast) * fake
                ).detach().requires_grad_(True)
                scores = model(interpolated).squeeze(-1)
                input_gradient = torch.autograd.grad(
                    scores.sum(),
                    interpolated,
                    create_graph=True,
                )[0]
                norms = input_gradient.flatten(start_dim=1).norm(dim=1)
                return ((norms - 1.0) ** 2).mean()

        result = gradient_penalty(
            model,
            real,
            fake,
            alpha=alpha,
            chunk_size=2,
            precision=torch.float64,
        )
        step = 1e-6
        worst_error = 0.0
        for parameter, analytic_gradient in zip(
            model.parameters(),
            result.parameter_gradients,
        ):
            for index in range(parameter.numel()):
                with torch.no_grad():
                    parameter.flatten()[index].add_(step)
                    plus = standard_penalty().detach().item()
                    parameter.flatten()[index].sub_(2.0 * step)
                    minus = standard_penalty().detach().item()
                    parameter.flatten()[index].add_(step)
                finite_difference = (plus - minus) / (2.0 * step)
                analytic = float(analytic_gradient.flatten()[index])
                denominator = max(abs(finite_difference), abs(analytic), 1e-12)
                worst_error = max(
                    worst_error,
                    abs(finite_difference - analytic) / denominator,
                )
        self.assertLess(worst_error, 1e-5)


class WorkerIdentityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        set_threads()
        torch.manual_seed(50004)
        cls.batch_size = 37
        cls.input_dim = 8
        cls.model = MLPCritic(cls.input_dim, (16, 16)).double()
        cls.real = torch.randn(
            cls.batch_size * 2,
            cls.input_dim,
            dtype=torch.float64,
        ).view(cls.batch_size, 2, cls.input_dim)[:, 0, :]
        cls.fake = torch.randn(cls.batch_size, cls.input_dim, dtype=torch.float64)
        cls.seed = 20261211
        cls.single = gradient_penalty(
            cls.model,
            cls.real,
            cls.fake,
            seed=cls.seed,
            chunk_size=7,
            precision=torch.float64,
        )

    def test_logical_workers_preserve_canonical_identities(self) -> None:
        for workers in [1, 2, 3, 4, 8]:
            for mode in ["contiguous", "strided"]:
                result = run_worker_gradient_penalty(
                    self.model,
                    self.real,
                    self.fake,
                    workers=workers,
                    mode=mode,
                    backend="sequential",
                    seed=self.seed,
                    chunk_size=7,
                    precision=torch.float64,
                )
                expected_shards = make_shards(self.batch_size, workers, mode)
                self.assertEqual(len(result.worker_reports), len(expected_shards))
                for report, shard in zip(result.worker_reports, expected_shards):
                    self.assertEqual(report.rank, shard.rank)
                    self.assertTrue(torch.equal(report.sample_ids, shard.indices))
                    self.assertTrue(
                        torch.allclose(
                            result.interpolation[report.sample_ids],
                            report.interpolation,
                            atol=1e-12,
                            rtol=1e-12,
                        )
                    )

                self.assertEqual(
                    result.sample_ids.tolist(),
                    list(range(self.batch_size)),
                )
                self.assertLess(
                    max_relative_error(result.penalty, self.single.penalty),
                    1e-6,
                    msg=f"workers={workers}, mode={mode}",
                )
                self.assertLess(
                    max_relative_error(
                        result.input_gradients,
                        self.single.input_gradients,
                    ),
                    1e-6,
                    msg=f"workers={workers}, mode={mode}",
                )
                for actual, expected in zip(
                    result.parameter_gradients,
                    self.single.parameter_gradients,
                ):
                    self.assertLess(
                        max_relative_error(actual, expected),
                        1e-6,
                        msg=f"workers={workers}, mode={mode}",
                    )

    @unittest.skipUnless(os.name == "posix", "fork process pool is POSIX-only")
    def test_process_workers_match_single_machine_result(self) -> None:
        result = run_worker_gradient_penalty(
            self.model,
            self.real,
            self.fake,
            workers=2,
            mode="contiguous",
            backend="process",
            seed=self.seed,
            chunk_size=4,
            precision=torch.float64,
        )
        self.assertLess(max_relative_error(result.penalty, self.single.penalty), 1e-6)
        self.assertLess(
            max_relative_error(result.input_gradients, self.single.input_gradients),
            1e-6,
        )
        for actual, expected in zip(
            result.parameter_gradients,
            self.single.parameter_gradients,
        ):
            self.assertLess(max_relative_error(actual, expected), 1e-6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
