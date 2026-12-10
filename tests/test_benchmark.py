import unittest

from tensor_relay.benchmark import benchmark_throughput, generate_dropout_like_workload
from tensor_relay.compression import preferred_sparse_profile


class BenchmarkTests(unittest.TestCase):
    def test_small_benchmark_roundtrip_and_payload(self) -> None:
        tensors = generate_dropout_like_workload(
            count=2, shape=(2, 8, 8, 8), nonzero_probability=0.25, seed=99
        )
        report = benchmark_throughput(
            tensors,
            repeats=1,
            bandwidth_bytes_per_second=1.0e12,
            latency_s=0.0,
            profile=preferred_sparse_profile(),
        )
        self.assertTrue(report["roundtrip_exact"])
        self.assertTrue(report["payload_gate_pass"])
        self.assertGreaterEqual(report["compressed"]["payload_reduction"], 0.55)


if __name__ == "__main__":
    unittest.main()
