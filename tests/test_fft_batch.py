from __future__ import annotations

import cmath
import math
import random
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from complex_fft_batch import BatchFFT, batch_fft, dft_bin_indices, fft
from complex_fft_batch._native import lib, version
from high_precision_reference import high_precision_dft, spectrum_relative_error

try:
    import numpy as np
except Exception:
    np = None


ALL_LENGTHS = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
    17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32,
    33, 34, 35, 36, 39, 40, 48, 63, 64, 65, 72, 81, 96, 97, 100,
    125, 127, 128, 129, 192, 200, 243, 255, 256, 257, 300, 512,
    997, 1000, 1023, 1024, 1009,
]


def naive_dft(values: list[complex]) -> list[complex]:
    n = len(values)
    result = []
    for k in range(n):
        total = 0j
        for j, value in enumerate(values):
            total += value * cmath.exp(-2j * math.pi * k * j / n)
        result.append(total)
    return result


def random_complex_sequence(n: int, seed: int, scale: float = 2.0) -> list[complex]:
    rng = random.Random(seed)
    return [
        complex(rng.uniform(-scale, scale), rng.uniform(-scale, scale))
        for _ in range(n)
    ]


class EmptyAndSinglePointTests(unittest.TestCase):
    def test_empty_sequence_keeps_complex_contract(self) -> None:
        result = batch_fft([])
        self.assertEqual(result, [])
        self.assertIsInstance(result, list)
        self.assertEqual(dft_bin_indices(0), [])

    def test_empty_batch_rows(self) -> None:
        result = batch_fft([[], []])
        self.assertEqual(result, [[], []])

    def test_single_point_preserves_complex_type_and_bin_order(self) -> None:
        for value in (0, 1, -3, 1 + 2j, -4 - 5j, 3.25 - 0.5j):
            with self.subTest(value=value):
                result = fft([value])
                self.assertEqual(len(result), 1)
                self.assertIsInstance(result[0], complex)
                self.assertAlmostEqual(result[0].real, complex(value).real, places=12)
                self.assertAlmostEqual(result[0].imag, complex(value).imag, places=12)
                self.assertEqual(dft_bin_indices(1), [0])

    @unittest.skipIf(np is None, "NumPy is not installed")
    def test_numpy_empty_and_single(self) -> None:
        empty = batch_fft(np.empty((0,), dtype=np.complex128))
        self.assertEqual(empty.dtype, np.complex128)
        self.assertEqual(empty.shape, (0,))

        single = batch_fft(np.array([[1 + 2j]], dtype=np.complex128))
        self.assertEqual(single.dtype, np.complex128)
        self.assertEqual(single.shape, (1, 1))
        self.assertAlmostEqual(complex(single[0, 0]), 1 + 2j)


class FrequencyOrderAndTailTests(unittest.TestCase):
    def test_impulse_has_natural_bin_order(self) -> None:
        for n in ALL_LENGTHS[1:]:
            with self.subTest(n=n):
                result = batch_fft([1 + 0j] + [0j] * (n - 1))
                self.assertEqual(len(result), n)
                for k, value in enumerate(result):
                    self.assertAlmostEqual(value.real, 1.0, delta=1e-8)
                    self.assertAlmostEqual(value.imag, 0.0, delta=1e-8)
                self.assertEqual(dft_bin_indices(n), list(range(n)))

    def test_last_frequency_tone_is_bin_n_minus_1(self) -> None:
        lengths = [
            2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16, 17, 31,
            32, 33, 63, 64, 65, 97, 100, 127, 128, 129, 255, 256,
            257, 997, 1000, 1023, 1024, 1009,
        ]
        for n in lengths:
            with self.subTest(n=n):
                # x[n] = exp(-2*pi*i*n/N) is the DFT basis for k = N-1.
                tone = [
                    cmath.exp(-2j * math.pi * index / n)
                    for index in range(n)
                ]
                result = batch_fft(tone)
                last = result[-1]
                self.assertAlmostEqual(last.real, float(n), delta=1e-6 * n)
                self.assertAlmostEqual(last.imag, 0.0, delta=1e-6 * n)

                # The neighboring bins must not receive the tail identity.
                for k in range(n - 1):
                    self.assertLess(abs(result[k]), 1e-5 * n)

    def test_first_bin_is_dc(self) -> None:
        for n in (3, 7, 32, 100, 1000, 1023):
            values = random_complex_sequence(n, seed=n)
            result = batch_fft(values)
            expected_dc = sum(values, 0j)
            self.assertAlmostEqual(result[0].real, expected_dc.real, delta=1e-7 * n)
            self.assertAlmostEqual(result[0].imag, expected_dc.imag, delta=1e-7 * n)


class AccuracyTests(unittest.TestCase):
    def test_matches_double_naive_across_lengths(self) -> None:
        lengths = [n for n in ALL_LENGTHS if 0 < n <= 300] + [
            997, 1000, 1023, 1024, 1009
        ]
        for n in lengths:
            with self.subTest(n=n):
                values = random_complex_sequence(n, seed=1000 + n)
                actual = batch_fft(values)
                expected = naive_dft(values)
                scale = max((abs(value) for value in expected), default=1.0) or 1.0
                error = max(abs(a - b) for a, b in zip(actual, expected)) / scale
                self.assertLess(error, 1e-10, f"n={n} relative error={error}")

    def test_matches_decimal_high_precision_reference(self) -> None:
        cases = [
            (1, [1 + 2j]),
            (2, [1, 2 + 3j]),
            (3, [0.5, -1.25 + 0.25j, 2 - 1j]),
            (5, random_complex_sequence(5, seed=21, scale=1.5)),
            (7, random_complex_sequence(7, seed=22, scale=1.5)),
            (8, random_complex_sequence(8, seed=23, scale=1.5)),
            (11, random_complex_sequence(11, seed=24, scale=1.5)),
            (16, random_complex_sequence(16, seed=25, scale=1.5)),
            (31, random_complex_sequence(31, seed=26, scale=1.5)),
            (32, random_complex_sequence(32, seed=27, scale=1.5)),
            (33, random_complex_sequence(33, seed=28, scale=1.5)),
            (64, random_complex_sequence(64, seed=29, scale=1.5)),
        ]
        for n, values in cases:
            with self.subTest(n=n):
                actual = batch_fft(values)
                expected = high_precision_dft(values, precision=64)
                error = spectrum_relative_error(actual, expected)
                self.assertLess(error, 1e-7, f"high-precision relative error={error}")

    def test_extreme_amplitudes_remain_accurate_and_finite(self) -> None:
        extreme_cases = [
            [1.0e306] * 64,
            [1.0e306 if i % 2 == 0 else -1.0e306 for i in range(64)],
            [1.0e120 * (1 if i % 3 else -1) + 1.0e118j * (i - 32)
             for i in range(37)],
            [1.0e200 * math.cos(i * 0.7) + 1.0e199j * math.sin(i * 0.7)
             for i in range(1000)],
        ]
        for case_index, values in enumerate(extreme_cases):
            with self.subTest(case=case_index, n=len(values)):
                original = list(values)
                actual = batch_fft(values)
                self.assertEqual(values, original)
                self.assertEqual(len(actual), len(values))

                if len(values) <= 64:
                    expected = high_precision_dft(values, precision=70)
                    error = spectrum_relative_error(actual, expected)
                    self.assertLess(error, 1e-7, f"extreme error={error}")
                else:
                    expected = naive_dft(values)
                    scale = max(abs(value) for value in expected)
                    error = max(abs(a - b) for a, b in zip(actual, expected)) / scale
                    self.assertLess(error, 1e-8)

                # The selected amplitudes are below the binary64 DFT overflow range.
                self.assertTrue(all(math.isfinite(value.real) and math.isfinite(value.imag)
                                    for value in actual))

    def test_input_buffer_is_not_modified(self) -> None:
        values = random_complex_sequence(127, seed=77)
        before = [(value.real, value.imag) for value in values]
        _ = batch_fft(values)
        after = [(value.real, value.imag) for value in values]
        self.assertEqual(before, after)


class BatchIsolationTests(unittest.TestCase):
    def test_ragged_batches_use_their_own_lengths_and_identities(self) -> None:
        batch_a = [1.0 if i == 0 else 0.0 for i in range(4)]
        batch_b = [
            cmath.exp(-2j * math.pi * index / 8)
            for index in range(8)
        ]
        batch_c = random_complex_sequence(17, seed=91)
        batches = [batch_a, batch_b, batch_c]

        grouped = batch_fft(batches)
        separate = [batch_fft(row) for row in batches]

        self.assertEqual([len(row) for row in grouped], [4, 8, 17])
        for grouped_row, separate_row in zip(grouped, separate):
            self.assertEqual(len(grouped_row), len(separate_row))
            for actual, expected in zip(grouped_row, separate_row):
                self.assertLess(abs(actual - expected), 1e-9)

        self.assertAlmostEqual(grouped[1][-1].real, 8.0, delta=1e-7)
        self.assertAlmostEqual(grouped[1][-1].imag, 0.0, delta=1e-7)
        self.assertAlmostEqual(grouped[0][0], 1 + 0j, places=12)

    def test_repeated_changing_lengths_do_not_cross_contaminate(self) -> None:
        kernel = BatchFFT()
        lengths = [4, 8, 3, 16, 5, 32, 7, 64, 11, 1000]
        for round_index in range(3):
            for n in lengths:
                values = random_complex_sequence(n, seed=5000 + round_index * 1000 + n)
                actual = kernel.transform(values)
                expected = naive_dft(values) if n <= 128 else batch_fft(values)
                self.assertEqual(len(actual), n)
                error = max(abs(a - b) for a, b in zip(actual, expected))
                scale = max(abs(value) for value in expected) or 1.0
                self.assertLess(error / scale, 1e-9, f"round={round_index} n={n}")

    def test_continuous_equal_batch_rows_are_independent(self) -> None:
        rng = random.Random(1234)
        n = 1000
        rows = [
            [complex(rng.uniform(-1, 1), rng.uniform(-1, 1)) for _ in range(n)]
            for _ in range(6)
        ]
        grouped = batch_fft(rows)
        for row_index, row in enumerate(rows):
            separate = batch_fft(row)
            self.assertEqual(len(grouped[row_index]), n)
            error = max(
                abs(a - b) for a, b in zip(grouped[row_index], separate)
            ) / max(1.0, max(abs(value) for value in separate))
            self.assertLess(error, 1e-10, f"row={row_index} error={error}")

    @unittest.skipIf(np is None, "NumPy is not installed")
    def test_numpy_2d_batch(self) -> None:
        rng = np.random.default_rng(43)
        data = rng.normal(size=(5, 1023)) + 1j * rng.normal(size=(5, 1023))
        expected = np.fft.fft(data)
        actual = batch_fft(data)
        self.assertEqual(actual.dtype, np.complex128)
        self.assertEqual(actual.shape, data.shape)
        error = np.max(np.abs(actual - expected)) / np.max(np.abs(expected))
        self.assertLess(error, 1e-10)


class NonFiniteInputTests(unittest.TestCase):
    def test_nan_propagates_without_crash_or_input_change(self) -> None:
        for n in (1, 2, 3, 8, 33, 64, 1000):
            with self.subTest(n=n):
                values = random_complex_sequence(n, seed=700 + n)
                values[n // 2] = complex(float("nan"), 0.25)
                original = list(values)
                result = batch_fft(values)
                self.assertEqual(values, original)
                self.assertEqual(len(result), n)
                self.assertTrue(all(not math.isfinite(value.real) or
                                    not math.isfinite(value.imag)
                                    for value in result))

    def test_infinity_propagates_to_spectrum(self) -> None:
        values = [1 + 0j] * 16
        values[0] = complex(float("inf"), 0.0)
        original = list(values)
        result = batch_fft(values)
        self.assertEqual(values, original)
        self.assertEqual(len(result), 16)
        self.assertTrue(all(not math.isfinite(abs(value)) for value in result))

    def test_nonfinite_row_does_not_corrupt_normal_batch_rows(self) -> None:
        normal_a = random_complex_sequence(64, seed=801)
        bad = random_complex_sequence(64, seed=802)
        bad[3] = complex(float("nan"), float("inf"))
        normal_b = random_complex_sequence(64, seed=803)

        grouped = batch_fft([normal_a, bad, normal_b])
        expected_a = batch_fft(normal_a)
        expected_b = batch_fft(normal_b)
        for actual, expected in ((grouped[0], expected_a), (grouped[2], expected_b)):
            self.assertEqual(len(actual), len(expected))
            for left, right in zip(actual, expected):
                self.assertLess(abs(left - right), 1e-9)
        self.assertTrue(all(not math.isfinite(abs(value)) for value in grouped[1]))


class NativeAbiTests(unittest.TestCase):
    def test_version(self) -> None:
        self.assertEqual(version(), "1.0.0")
        self.assertTrue(lib.cfb_version())

    def test_invalid_arguments_return_error(self) -> None:
        status = lib.cfb_transform_batch(None, None, 1, 4, -1, None)
        self.assertEqual(status, -1)
        status = lib.cfb_transform_batch(
            _dummy_double_pointer(), _dummy_double_pointer(), 1, 4, 2, None
        )
        self.assertEqual(status, -1)


def _dummy_double_pointer():
    import ctypes

    return ctypes.POINTER(ctypes.c_double)()


if __name__ == "__main__":
    unittest.main(verbosity=2)
