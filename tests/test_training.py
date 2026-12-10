import unittest

import torch

from tensor_relay.training import (
    check_abnormal_numeric,
    check_world_size_numerics,
    run_payload_matrix,
)


class TrainingComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        torch.set_num_threads(1)

    def test_world_size_2_matches_reference(self) -> None:
        report = check_world_size_numerics(
            2, batch_size=2, spatial_size=8, tolerance=1e-6
        )
        self.assertTrue(report.pass_thresholds, report)
        self.assertLess(report.tensor_max_relative, 1e-6)
        self.assertLess(report.loss_max_relative, 1e-6)
        self.assertLess(report.gradient_max_relative, 1e-6)
        self.assertTrue(report.exact_roundtrip)

    def test_world_size_8_matches_reference(self) -> None:
        report = check_world_size_numerics(
            8, batch_size=2, spatial_size=8, tolerance=1e-6
        )
        self.assertTrue(report.pass_thresholds, report)
        self.assertLess(report.tensor_max_relative, 1e-6)
        self.assertLess(report.loss_max_relative, 1e-6)
        self.assertLess(report.gradient_max_relative, 1e-6)
        self.assertTrue(report.exact_roundtrip)

    def test_abnormal_magnitudes_preserve_loss_and_gradient(self) -> None:
        report = check_abnormal_numeric()
        self.assertTrue(report["pass"], report)
        self.assertLess(report["loss_relative"], 1e-6)
        self.assertLess(report["gradient_max_relative"], 1e-6)

    def test_payload_matrix_covers_extreme_node_counts(self) -> None:
        report = run_payload_matrix(
            (2, 8),
            batches=1,
            batch_size=2,
            spatial_size=8,
            profile="sparse-zlib",
        )
        self.assertTrue(report["pass"], report)
        self.assertGreaterEqual(report["payload_reduction"], 0.55)
        self.assertEqual([item["world_size"] for item in report["per_node"]], [2, 8])


if __name__ == "__main__":
    unittest.main()
