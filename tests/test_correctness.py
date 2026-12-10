import unittest

import torch

from mw_lp_matmul import LowPrecisionConfig, compare_linear_case


CORRECTNESS_CASES = [
    {
        "name": "empty_batch_four_workers",
        "in_features": 32,
        "out_features": 16,
        "row_count": 0,
        "num_workers": 4,
        "seed": 101,
    },
    {
        "name": "empty_batch_eight_workers",
        "in_features": 64,
        "out_features": 32,
        "row_count": 0,
        "num_workers": 8,
        "seed": 102,
    },
    {
        "name": "single_row_more_workers_than_rows",
        "in_features": 32,
        "out_features": 16,
        "row_count": 1,
        "num_workers": 8,
        "seed": 103,
    },
    {
        "name": "odd_row_and_feature_tails",
        "in_features": 127,
        "out_features": 121,
        "row_count": 137,
        "num_workers": 4,
        "seed": 104,
    },
    {
        "name": "large_odd_dimensions",
        "in_features": 1023,
        "out_features": 1021,
        "row_count": 131,
        "num_workers": 8,
        "seed": 105,
    },
    {
        "name": "continuous_three_dimensional_batch",
        "in_features": 64,
        "out_features": 48,
        "batch_shape": (4, 33),
        "num_workers": 4,
        "seed": 106,
    },
    {
        "name": "irregular_layer_narrow_output",
        "in_features": 64,
        "out_features": 193,
        "row_count": 256,
        "num_workers": 2,
        "seed": 107,
    },
    {
        "name": "irregular_layer_narrow_input",
        "in_features": 257,
        "out_features": 33,
        "row_count": 77,
        "num_workers": 3,
        "seed": 108,
    },
    {
        "name": "odd_square_layer_with_five_workers",
        "in_features": 129,
        "out_features": 129,
        "row_count": 65,
        "num_workers": 5,
        "seed": 109,
    },
    {
        "name": "no_bias_layer",
        "in_features": 48,
        "out_features": 24,
        "row_count": 97,
        "num_workers": 4,
        "seed": 110,
        "bias": False,
    },
]


class CorrectnessTests(unittest.TestCase):
    def test_irregular_empty_odd_and_continuous_grid(self):
        worst = {
            key: 0.0
            for key in ("forward", "input_gradient", "weight_gradient", "bias_gradient")
        }
        for case in CORRECTNESS_CASES:
            with self.subTest(case=case["name"], workers=case["num_workers"]):
                result = compare_linear_case(**case)
                self.assertTrue(
                    result.passed,
                    msg=self._format_failure(result),
                )
                for key in ("forward", "input_gradient", "weight_gradient"):
                    worst[key] = max(worst[key], result.__dict__[key]["normalized_max_error"])
                if result.bias_gradient is not None:
                    worst["bias_gradient"] = max(
                        worst["bias_gradient"],
                        result.bias_gradient["normalized_max_error"],
                    )

        # The implementation has a large margin over the 5e-3 contract.
        for key, value in worst.items():
            self.assertLess(value, 2.0e-3, f"worst {key} normalized error {value}")

    def test_different_worker_counts_match_reference(self):
        for workers in (1, 2, 3, 4, 8):
            with self.subTest(workers=workers):
                result = compare_linear_case(
                    name=f"worker-count-{workers}",
                    in_features=48,
                    out_features=32,
                    row_count=64,
                    num_workers=workers,
                    seed=200 + workers,
                    input_scale=0.6,
                    upstream_scale=0.25,
                )
                self.assertTrue(result.passed, msg=self._format_failure(result))
                self.assertTrue(result.output_status["all_finite"])

    def test_strict_absolute_error_on_small_controlled_layer(self):
        config = LowPrecisionConfig(
            dtype=torch.float16,
            accumulation_dtype=torch.float32,
            output_dtype=torch.float16,
            torch_threads=1,
        )
        result = compare_linear_case(
            name="strict-absolute-small",
            in_features=48,
            out_features=32,
            row_count=64,
            num_workers=4,
            seed=314159,
            input_scale=0.2,
            upstream_scale=0.1,
            config=config,
            tolerance=5.0e-3,
        )
        self.assertTrue(result.passed, msg=self._format_failure(result))
        self.assertLess(result.forward["max_absolute_error"], 5.0e-3)
        self.assertLess(result.input_gradient["max_absolute_error"], 5.0e-3)
        self.assertLess(result.weight_gradient["max_absolute_error"], 5.0e-3)
        self.assertLess(result.bias_gradient["max_absolute_error"], 5.0e-3)

    @staticmethod
    def _format_failure(result) -> str:
        return (
            f"{result.name} W={result.num_workers} failed; "
            f"forward={result.forward}, input_grad={result.input_gradient}, "
            f"weight_grad={result.weight_gradient}, bias_grad={result.bias_gradient}, "
            f"status={result.output_status}"
        )


if __name__ == "__main__":
    unittest.main()
