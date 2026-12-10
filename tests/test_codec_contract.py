from __future__ import annotations

import math
import tempfile
import unittest
from array import array

from gradient_codec.benchmark import BenchmarkConfig, NetworkModel
from gradient_codec.framing import FrameError, decode_frame, encode_frame
from gradient_codec.native import NATIVE_AVAILABLE
from gradient_codec.nodes import CorruptOnceLink, DropOnceLink, NodeGuard, send_reliable
from gradient_codec.quant import (
    decode_vector,
    encode_vector,
    encode_vector_python,
)
from gradient_codec.scenario import GradientScenario, shard_bounds
from gradient_codec.session import CodecSession
from gradient_codec.trainer import LongHorizonConfig, run_long_horizon


class CodecFormatTests(unittest.TestCase):
    def test_roundtrip_preserves_zeros_tiny_and_outliers(self) -> None:
        values = array("d", [0.0, 1.0e-12, -1.0e-9, 0.25, -0.75, 1.0e6])
        values.extend(0.1 * math.sin(i) for i in range(60))
        payload = encode_vector(values)
        decoded = decode_vector(payload, len(values))

        self.assertEqual(len(decoded), len(values))
        self.assertEqual(decoded[0], 0.0)
        self.assertEqual(decoded[5], 1.0e6)
        normal_error = max(
            abs(values[i] - decoded[i])
            for i in range(len(values))
            if i not in {2, 5}
        )
        self.assertLess(normal_error, 2.0e-4)

    def test_native_and_python_formats_are_byte_identical(self) -> None:
        if not NATIVE_AVAILABLE:
            self.skipTest("C kernel is unavailable")
        values = [0.0, 1.0e-10, 3.2, -4.1, 9.0e5] * 25
        self.assertEqual(encode_vector(values), encode_vector_python(values))

    def test_compression_ratio_for_dense_workload(self) -> None:
        gradient = GradientScenario(parameter_count=4096, worker_count=4).gradient(7)
        payload = encode_vector(gradient)
        self.assertLess(len(payload) / (len(gradient) * 8), 0.40)

    def test_shard_bounds_cover_vector_once(self) -> None:
        bounds = shard_bounds(100, 4)
        self.assertEqual(bounds[0], (0, 25))
        self.assertEqual(bounds[-1], (75, 100))
        self.assertEqual(sum(end - start for start, end in bounds), 100)
        for previous, current in zip(bounds, bounds[1:]):
            self.assertEqual(previous[1], current[0])


class SessionCorrectionTests(unittest.TestCase):
    def test_tiny_values_are_reconciled_instead_of_lost(self) -> None:
        length = 64
        session = CodecSession(0, length, reconcile_every=4)
        raw_sum = [0.0] * length
        applied_sum = [0.0] * length

        for step in range(1, 13):
            gradient = [0.0] * length
            for index in range(length):
                if index % 7 == 0:
                    gradient[index] = 0.0
                elif index % 3 == 0:
                    gradient[index] = 1.0e-12 * (1 + index % 5)
                else:
                    gradient[index] = 0.01 * math.sin(index + step)
                raw_sum[index] += gradient[index]

            packet = session.encode_step(gradient, step)
            for index, value in enumerate(packet.decoded):
                applied_sum[index] += value
            if packet.correction is not None:
                for index, value in enumerate(packet.correction):
                    applied_sum[index] += value

        self.assertLess(max(abs(a - b) for a, b in zip(applied_sum, raw_sum)), 1.0e-12)
        self.assertTrue(all(raw_sum[i] == 0.0 for i in range(0, length, 7)))


class FramingAndNodeTests(unittest.TestCase):
    def test_frame_crc_detects_truncation_and_corruption(self) -> None:
        frame = encode_frame(1, 2, 2, b"gradient-payload")
        self.assertEqual(decode_frame(frame).payload, b"gradient-payload")
        with self.assertRaises(FrameError):
            decode_frame(frame[:-1])
        corrupted = bytearray(frame)
        corrupted[20] ^= 0xFF
        with self.assertRaises(FrameError):
            decode_frame(bytes(corrupted))

    def test_reliable_link_recovers_from_corruption_and_drop(self) -> None:
        frame = encode_frame(2, 3, 2, encode_vector([0.1, 0.2, 0.3] * 16))
        _received, decoded = send_reliable(CorruptOnceLink(), frame)
        self.assertAlmostEqual(decode_vector(decoded.payload, 48)[0], 0.1, delta=2e-5)
        _received, dropped = send_reliable(DropOnceLink(), frame)
        self.assertEqual(dropped.payload, decode_frame(frame).payload)

    def test_node_guard_replaces_non_finite_values(self) -> None:
        values = array("d", [1.0, float("nan"), float("inf"), -float("inf")])
        sanitized, report = NodeGuard.sanitize(values)
        self.assertEqual((report.nan_count, report.positive_inf_count,
                          report.negative_inf_count, report.replacement_count),
                         (1, 1, 1, 3))
        self.assertTrue(all(math.isfinite(value) for value in sanitized))


class LongHorizonContractTests(unittest.TestCase):
    def test_300_steps_meet_accuracy_payload_and_storage(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            report = run_long_horizon(
                LongHorizonConfig(
                    steps=300,
                    parameter_count=2048,
                    worker_count=4,
                    reconcile_every=15,
                    checkpoint_dir=directory,
                )
            )

        metrics = report["metrics"]
        self.assertTrue(report["passed"], report["checks"])
        self.assertLess(metrics["final_relative_deviation"], 0.0001)
        self.assertLess(metrics["max_relative_deviation"], 0.0001)
        self.assertGreaterEqual(metrics["payload_reduction"], 0.60)
        self.assertLessEqual(
            metrics["checkpoint_extra_ratio_to_parameter_bytes"], 0.10
        )
        self.assertGreater(metrics["zero_observations"], 0)
        self.assertGreater(metrics["tiny_observations_le_1e-4"], 0)
        self.assertGreaterEqual(metrics["non_finite_replacements"], 1)


class WorkerReplacementTests(unittest.TestCase):
    def test_replaced_worker_reproduces_boundary_state(self) -> None:
        steps = 30
        parameter_count = 1024
        worker_count = 4
        learning_rate = 0.01
        bounds = shard_bounds(parameter_count, worker_count)
        scenario = GradientScenario(
            seed=20261211,
            parameter_count=parameter_count,
            worker_count=worker_count,
        )

        def run(*, fail_worker: int | None = None) -> array[float]:
            parameters = array(
                "d",
                (1.2 + 0.02 * (index % 17) for index in range(parameter_count)),
            )
            sessions = [
                CodecSession(worker, end - start, reconcile_every=5)
                for worker, (start, end) in enumerate(bounds)
            ]
            for step in range(1, steps + 1):
                raw = scenario.gradient(step)
                guarded, _report = NodeGuard.sanitize(raw)
                for worker, (start, end) in enumerate(bounds):
                    if fail_worker == worker and step == 11:
                        sessions[worker] = CodecSession(
                            worker, end - start, reconcile_every=5
                        )
                    packet = sessions[worker].encode_step(guarded[start:end], step)
                    main_frame = decode_frame(packet.main_frame)
                    decoded = decode_vector(main_frame.payload, end - start)
                    for index, value in enumerate(decoded):
                        parameters[start + index] -= learning_rate * value
                    if packet.correction_frame is not None:
                        correction_frame = decode_frame(packet.correction_frame)
                        correction = array("d")
                        correction.frombytes(correction_frame.payload)
                        for index, value in enumerate(correction):
                            parameters[start + index] -= learning_rate * value
            return parameters

        continuous = run()
        replaced = run(fail_worker=2)
        self.assertEqual(
            max(abs(a - b) for a, b in zip(continuous, replaced)), 0.0
        )


class NetworkModelTests(unittest.TestCase):
    def test_lower_bandwidth_increases_modeled_transfer_time(self) -> None:
        worker_bytes = [131096] * 4
        frame_counts = [1] * 4
        fast = NetworkModel(100.0, 0.15)
        slow = NetworkModel(16.0, 0.15)
        self.assertGreater(
            slow.step_network_ms(worker_bytes, frame_counts),
            fast.step_network_ms(worker_bytes, frame_counts),
        )
        self.assertEqual(BenchmarkConfig().bandwidth_mbps, 16.0)


if __name__ == "__main__":
    unittest.main()
