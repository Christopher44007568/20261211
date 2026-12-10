import unittest

from mw_lp_matmul.benchmark import (
    MEMORY_OVERHEAD_GATE,
    SPEEDUP_GATE,
    run_benchmark,
)


class PerformanceGateTests(unittest.TestCase):
    def test_default_profile_meets_speed_and_memory_gates(self):
        report = run_benchmark(
            warmup_iterations=3,
            measured_iterations=11,
            workers=8,
            torch_threads=1,
            memory_samples=1,
        )
        self.assertTrue(report.passed, msg=report.render())
        self.assertGreaterEqual(report.pair_speedup_median, SPEEDUP_GATE)
        self.assertLess(report.memory_ratio, 1.0 + MEMORY_OVERHEAD_GATE)
        self.assertTrue(report.candidate_finite)

    def test_worker_count_profiles_run(self):
        for workers in (1, 2, 4):
            report = run_benchmark(
                warmup_iterations=1,
                measured_iterations=5,
                workers=workers,
                torch_threads=1,
                run_memory=False,
                m=2048,
                k=512,
                n=512,
            )
            self.assertTrue(report.candidate_finite)
            self.assertGreater(report.candidate_median_ms, 0.0)


if __name__ == "__main__":
    unittest.main()
