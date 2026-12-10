import statistics
import time
import unittest

from gradnoise.engine import ParameterServer, run_noiseless_baseline
from gradnoise.model import SyntheticData


class TestThroughputAndBudget(unittest.TestCase):
    def _ratio(self, dimension, repeats=7):
        data = SyntheticData(num_samples=400, dimension=dimension, seed=101)
        noisy_times = []
        baseline_times = []
        # Warm-up to remove allocation and import effects from timed runs.
        ParameterServer(data, 4, seed=101).run(10)
        run_noiseless_baseline(data, 4, 10, 0.05)
        for _ in range(repeats):
            server = ParameterServer(data, 4, seed=101)
            start = time.perf_counter()
            server.run(20)
            noisy_times.append(time.perf_counter() - start)

            start = time.perf_counter()
            run_noiseless_baseline(data, 4, 20, 0.05)
            baseline_times.append(time.perf_counter() - start)
        ratio = statistics.median(baseline_times) / statistics.median(noisy_times)
        return ratio, server.noise_memory_ratio()

    def test_throughput_meets_ninety_percent_at_scale(self):
        # Representative production-sized workloads where the per-coordinate
        # Python overhead of noise is amortized over real gradient work.
        for dimension in (500, 1000):
            with self.subTest(dimension=dimension):
                ratio, memory_ratio = self._ratio(dimension)
                self.assertGreaterEqual(
                    ratio,
                    0.9,
                    "throughput ratio %.3f below 0.9 at dim %d"
                    % (ratio, dimension),
                )
                self.assertLessEqual(memory_ratio, 0.10)

    def test_noise_memory_never_exceeds_ten_percent(self):
        for dimension in (10, 25, 100, 500, 2000):
            data = SyntheticData(40, dimension, seed=3)
            for workers in (1, 2, 4):
                server = ParameterServer(data, workers, seed=3)
                self.assertLessEqual(
                    server.noise_memory_ratio(),
                    0.10,
                    (dimension, workers),
                )


if __name__ == "__main__":
    unittest.main()
