import math
import unittest

from dynamic_gradient_clipping import (
    HEADER,
    DynamicGradientClipper,
    decode_shard,
    effective_count,
    encode_shard,
    max_relative_deviation,
    pack_float64_shard,
    reference_step,
    relative_parameter_deviation,
    sharded_step,
)


class WireCodecTests(unittest.TestCase):
    def test_empty_shard_still_carries_a_message(self):
        message = encode_shard([])

        self.assertEqual(len(message), HEADER.size)
        self.assertEqual(decode_shard(message), [])

    def test_zero_and_effective_count_are_preserved(self):
        values = [0.0, -0.0, 1.5, -2.5, 0.0]
        message = encode_shard(values)

        decoded = decode_shard(message)
        self.assertEqual(decoded, values)
        self.assertEqual(effective_count(decoded), 2)

    def test_float32_roundtrip_stays_within_budget(self):
        values = [
            -1.23456789,
            1.0e-30,
            3.14159265,
            -1.0e30,
            0.0,
        ]
        decoded = decode_shard(encode_shard(values))

        self.assertLessEqual(
            max_relative_deviation(values, decoded),
            1.0e-6,
        )

    def test_block_format_covers_float64_dynamic_range(self):
        values = [5.0e-324, 1.0, 1.7976931348623157e308]
        decoded = decode_shard(encode_shard(values))

        self.assertEqual(
            [math.copysign(1.0, value) for value in decoded],
            [1.0, 1.0, 1.0],
        )
        self.assertLessEqual(
            max_relative_deviation(values, decoded),
            1.0e-6,
        )
        self.assertEqual(effective_count(decoded), 3)

    def test_block_format_rounding_budget(self):
        value = math.pi * 1.0e290
        decoded = decode_shard(encode_shard([value]))[0]

        self.assertLess(abs(decoded - value) / value, 1.0e-6)

    def test_non_finite_values_are_rejected(self):
        for invalid in (math.nan, math.inf, -math.inf):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    encode_shard([invalid])

    def test_malformed_message_is_rejected(self):
        message = bytearray(encode_shard([1.0, 2.0]))
        message[8] = 7

        with self.assertRaises(ValueError):
            decode_shard(bytes(message))


class ClippingTests(unittest.TestCase):
    def test_zero_norm_returns_zero_without_state(self):
        clipper = DynamicGradientClipper()

        self.assertEqual(clipper.threshold([0.0, 0.0]), 0.0)
        self.assertEqual(clipper.clip([0.0, 0.0]), [0.0, 0.0])

    def test_burst_outlier_does_not_change_a_later_scale(self):
        clipper = DynamicGradientClipper()
        normal = [1.0, 1.01, 0.99, 1.02, 0.98]
        burst = [1.0, 1.01, 0.99, 1.02, 100.0]

        clipped_burst = clipper.clip(burst)
        clipped_recovery = clipper.clip(normal)

        self.assertEqual(len(clipped_burst), len(burst))
        self.assertEqual(effective_count(clipped_burst), effective_count(burst))
        self.assertNotEqual(clipped_burst, burst)
        self.assertEqual(clipped_recovery, normal)
        self.assertEqual(vars(clipper), {"outlier_factor": 3.0})

    def test_discrete_zero_mad_fallback_clips_only_extreme_value(self):
        values = [0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 100.0]
        clipped = DynamicGradientClipper().clip(values)

        self.assertEqual(clipped[:-1], values[:-1])
        self.assertEqual(clipped[-1], DynamicGradientClipper().threshold(values))


class ShardedTrajectoryTests(unittest.TestCase):
    def test_empty_and_zero_shards_are_counted_and_not_skipped(self):
        params = [0.0] * 7
        shards = [[], [1.0, 0.0, -2.0], [], [0.0, 3.0, -0.0, 0.0]]
        result = sharded_step(
            params,
            shards,
            0.1,
            DynamicGradientClipper(),
        )

        self.assertEqual(len(result.messages), 4)
        self.assertTrue(all(message for message in result.messages))
        self.assertEqual(result.effective_count, 3)
        self.assertTrue(result.trajectory_ok)
        self.assertTrue(result.clipped_branch_matches)

    def test_sharded_matches_single_machine_step_budget(self):
        params = [0.2, -0.3, 0.5, 0.1, -0.4, 0.7]
        shards = [[1.0, 0.0], [1.02, 0.98], [100.0, -1.01]]
        clipper = DynamicGradientClipper()

        full_gradient = [value for shard in shards for value in shard]
        expected = reference_step(params, full_gradient, 0.05, clipper)
        result = sharded_step(params, shards, 0.05, clipper)

        self.assertTrue(result.trajectory_ok)
        self.assertEqual(
            relative_parameter_deviation(expected, result.params),
            result.max_relative_deviation,
        )
        self.assertLessEqual(result.max_relative_deviation, 1.0e-6)
        self.assertTrue(result.clipped_branch_matches)

    def test_high_dynamic_range_preserves_count_and_trajectory_budget(self):
        params = [0.1, -0.2, 0.3]
        shards = [[1.0e-300], [1.0], [1.0e300]]
        result = sharded_step(
            params,
            shards,
            0.01,
            DynamicGradientClipper(),
        )

        self.assertEqual(result.effective_count, 3)
        self.assertTrue(result.trajectory_ok)
        self.assertLessEqual(result.max_relative_deviation, 1.0e-6)
        self.assertTrue(result.clipped_branch_matches)

    def test_communication_reduction_requires_matching_trajectory(self):
        shards = [
            [1.0, 0.0, -2.0, 4.0, -0.5, 2.0, 3.0, -1.0],
            [3.0, -4.0, 0.0, 2.0, 1.0, -3.0, 0.0, 5.0],
        ]
        params = [0.1] * 16
        result = sharded_step(
            params,
            shards,
            0.1,
            DynamicGradientClipper(),
        )
        baseline = sum(len(pack_float64_shard(shard)) for shard in shards)

        self.assertTrue(result.trajectory_ok)
        self.assertGreaterEqual(result.communication_saving, 0.40)
        self.assertEqual(result.reference_communication_bytes, baseline)

    def test_trajectory_fork_zeros_network_saving(self):
        forked = sharded_step(
            [0.1] * 2,
            [[1.0], [2.0]],
            0.1,
            DynamicGradientClipper(),
            deviation_limit=-1.0,
        )

        self.assertFalse(forked.trajectory_ok)
        self.assertEqual(forked.communication_saving, 0.0)


if __name__ == "__main__":
    unittest.main()
