import unittest

from hardbox.benchmark import run_benchmark


class ScreeningPerformanceTests(unittest.TestCase):
    def test_sparse_filter_meets_speed_and_resource_budget(self) -> None:
        report = run_benchmark(
            candidate_count=2000,
            ground_truth_count=200,
            iou_threshold=0.5,
            seed=11,
        )
        self.assertTrue(report.hits_identical)
        self.assertGreaterEqual(report.speedup, 2.0, report)
        self.assertLess(report.memory_ratio, 0.30, report)


if __name__ == "__main__":
    unittest.main()
