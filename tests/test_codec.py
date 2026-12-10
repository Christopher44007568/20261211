import unittest

import numpy as np

from tensor_relay.codec import decode_float32, encode_float32
from tensor_relay.compression import zstd_available
from tensor_relay.benchmark import generate_dropout_like_workload


class CodecRoundTripTests(unittest.TestCase):
    def assert_bits_equal(self, original: np.ndarray, decoded: np.ndarray) -> None:
        self.assertEqual(original.shape, decoded.shape)
        self.assertEqual(original.dtype, decoded.dtype)
        self.assertTrue(
            np.array_equal(original.view(np.uint32), decoded.view(np.uint32)),
            "IEEE-754 bits were not preserved",
        )

    def test_empty_tensors_preserve_shape(self) -> None:
        cases = [np.zeros((0,), dtype=np.float32), np.zeros((0, 16, 8, 8), np.float32)]
        for tensor in cases:
            for profile in ("sparse-zlib", "raw-zlib", "raw", "auto"):
                with self.subTest(profile=profile, shape=tensor.shape):
                    payload = encode_float32(tensor, profile=profile)
                    decoded = decode_float32(payload)
                    self.assert_bits_equal(tensor, decoded)
                    self.assertEqual(decoded.size, 0)

    def test_random_and_signed_zero_round_trip_for_all_profiles(self) -> None:
        rng = np.random.default_rng(20261211)
        tensor = rng.normal(size=(3, 17, 31)).astype(np.float32)
        tensor[0, 0, 0] = 0.0
        tensor[0, 0, 1] = -0.0
        tensor[1, :, :] = np.where(rng.random((17, 31)) < 0.5, 0.0, tensor[1, :, :])

        profiles = ["sparse-zlib", "raw-zlib", "raw", "auto"]
        if zstd_available():
            profiles.append("sparse-zstd")

        for profile in profiles:
            with self.subTest(profile=profile):
                payload = encode_float32(tensor, profile=profile)
                decoded = decode_float32(payload)
                self.assert_bits_equal(tensor, decoded)

    def test_extreme_and_special_ieee_values_are_preserved(self) -> None:
        tensor = np.array(
            [
                0.0,
                -0.0,
                1.0e30,
                -1.0e30,
                1.0e-30,
                -1.0e-30,
                np.finfo(np.float32).max,
                np.finfo(np.float32).tiny,
                np.inf,
                -np.inf,
                np.nan,
            ],
            dtype=np.float32,
        )
        for profile in ("sparse-zlib", "auto"):
            with self.subTest(profile=profile):
                payload = encode_float32(tensor, profile=profile)
                decoded = decode_float32(payload)
                self.assert_bits_equal(tensor, decoded)

    def test_dropout_like_workload_meets_payload_gate(self) -> None:
        tensors = generate_dropout_like_workload(
            count=2, shape=(4, 16, 16, 16), seed=123
        )
        raw_bytes = sum(tensor.nbytes for tensor in tensors)
        encoded_bytes = 0
        for tensor in tensors:
            payload = encode_float32(tensor, profile="sparse-zlib")
            encoded_bytes += payload.encoded_bytes
            self.assert_bits_equal(tensor, decode_float32(payload))

        reduction = 1.0 - encoded_bytes / raw_bytes
        self.assertGreaterEqual(reduction, 0.55)


if __name__ == "__main__":
    unittest.main()
