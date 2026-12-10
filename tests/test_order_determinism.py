import unittest

import torch

from mw_lp_matmul import MultiWorkerLowPrecisionLinear, compare_tensors, tensor_status


class OrderDeterminismTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(777)
        cls.in_features = 127
        cls.out_features = 121
        cls.row_count = 137
        cls.reference = torch.nn.Linear(cls.in_features, cls.out_features)
        cls.x = torch.randn(cls.row_count, cls.in_features)

    def test_shard_permutations_produce_bitwise_same_output_and_status(self):
        module = MultiWorkerLowPrecisionLinear(
            self.in_features,
            self.out_features,
            num_workers=4,
            torch_threads=1,
        )
        module.load_state_dict(self.reference.state_dict())
        orders = [
            None,
            (0, 1, 2, 3),
            (3, 2, 1, 0),
            (2, 0, 3, 1),
            (1, 3, 0, 2),
        ]
        outputs = []
        statuses = []
        try:
            for order in orders:
                output = module(self.x, shard_order=order).detach().clone()
                outputs.append(output)
                statuses.append(tensor_status(output))
        finally:
            module.close()

        self.assertTrue(all(status == statuses[0] for status in statuses))
        for output in outputs[1:]:
            self.assertTrue(torch.equal(output, outputs[0]))

    def test_nan_and_inf_masks_are_order_invariant(self):
        module = MultiWorkerLowPrecisionLinear(
            self.in_features,
            self.out_features,
            num_workers=4,
            torch_threads=1,
        )
        module.load_state_dict(self.reference.state_dict())
        x_bad = self.x.clone()
        x_bad[7, 10] = float("nan")
        x_bad[20, 20] = float("inf")
        try:
            canonical = module(x_bad)
            canonical_nan = torch.isnan(canonical)
            canonical_inf = torch.isinf(canonical)
            canonical_status = tensor_status(canonical)

            for order in ((3, 2, 1, 0), (2, 0, 3, 1)):
                reordered = module(x_bad, shard_order=order)
                self.assertTrue(torch.equal(torch.isnan(reordered), canonical_nan))
                self.assertTrue(torch.equal(torch.isinf(reordered), canonical_inf))
                self.assertEqual(tensor_status(reordered), canonical_status)
        finally:
            module.close()

    def test_worker_counts_have_same_element_status_and_numeric_contract(self):
        outputs = {}
        statuses = {}
        for workers in (1, 2, 3, 4, 8):
            module = MultiWorkerLowPrecisionLinear(
                self.in_features,
                self.out_features,
                num_workers=workers,
                torch_threads=1,
            )
            module.load_state_dict(self.reference.state_dict())
            try:
                outputs[workers] = module(self.x).detach().float().clone()
                statuses[workers] = tensor_status(outputs[workers])
            finally:
                module.close()

        expected_count = self.row_count * self.out_features
        for workers, status in statuses.items():
            self.assertEqual(status["element_count"], expected_count)
            self.assertEqual(status["finite_count"], expected_count)
            self.assertEqual(status["nan_count"], 0)
            self.assertTrue(status["all_finite"])
            metrics = compare_tensors(outputs[workers], outputs[1])
            self.assertLess(metrics.normalized_max_error, 5.0e-3)
            self.assertLess(metrics.relative_frobenius_error, 5.0e-3)


if __name__ == "__main__":
    unittest.main()
