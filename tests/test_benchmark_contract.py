import unittest

from dcgn.benchmark import memory_probe


class BenchmarkContractTests(unittest.TestCase):
    def test_accounted_extra_memory_is_below_35_percent(self):
        report = memory_probe(
            sample_count=4,
            channels=32,
            spatial_count=512,
            group_count=4,
            node_count=2,
            seed=301,
        )
        self.assertTrue(report["passed_accounted_memory"])
        self.assertLess(report["workspace_ratio_to_node_activation"], 0.35)
        self.assertEqual(report["per_element_temporary_buffers"], 0)
        self.assertFalse(report["output_allocated_separately"])


if __name__ == "__main__":
    unittest.main()
