import random
import unittest
from math import isqrt

from segmented_sieve import prime_set_in_range, primes_in_range, segmented_primes


def naive_primes_through(limit):
    if limit < 2:
        return []
    composite = bytearray(limit + 1)
    composite[0] = composite[1] = 1
    for value in range(2, isqrt(limit) + 1):
        if not composite[value]:
            composite[value * value::value] = b"\x01" * (
                (limit - value * value) // value + 1
            )
    return [value for value in range(2, limit + 1) if not composite[value]]


def trial_division_is_prime(value):
    if value < 2:
        return False
    if value == 2:
        return True
    if value % 2 == 0:
        return False
    divisor = 3
    while divisor * divisor <= value:
        if value % divisor == 0:
            return False
        divisor += 2
    return True


def deterministic_is_prime(value):
    if value < 2:
        return False
    small_primes = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
    if value in small_primes:
        return True
    if any(value % prime == 0 for prime in small_primes):
        return False

    d = value - 1
    s = 0
    while d % 2 == 0:
        s += 1
        d //= 2

    # These bases are deterministic for every unsigned 64-bit integer.
    for witness in (2, 325, 9375, 28178, 450775, 9780504, 1795265022):
        if witness % value == 0:
            continue
        x = pow(witness, d, value)
        if x in (1, value - 1):
            continue
        for _ in range(s - 1):
            x = x * x % value
            if x == value - 1:
                break
        else:
            return False
    return True


class SegmentedSieveTests(unittest.TestCase):
    def test_empty_and_low_intervals(self):
        for low, high in [
            (0, 1),
            (10, 9),
            (8, 8),
            (-10, 1),
            (4, 4),
        ]:
            with self.subTest(low=low, high=high):
                self.assertEqual(primes_in_range(low, high), [])

    def test_small_full_ranges_match_naive_sieve(self):
        for high in range(2, 300):
            self.assertEqual(primes_in_range(0, high), naive_primes_through(high))

    def test_boundaries_are_inclusive(self):
        self.assertEqual(primes_in_range(17, 17), [17])
        self.assertEqual(primes_in_range(23, 29), [23, 29])
        self.assertEqual(primes_in_range(24, 28), [])
        self.assertEqual(primes_in_range(2, 3), [2, 3])

    def test_narrow_intervals_with_every_segment_size(self):
        low, high = 88, 127
        expected = [
            value for value in range(low, high + 1) if trial_division_is_prime(value)
        ]
        for segment_size in range(1, 12):
            self.assertEqual(
                primes_in_range(low, high, segment_size=segment_size), expected
            )

    def test_large_single_numbers(self):
        # 104729 is the 10,000th prime; 1,000,003 is also prime.
        self.assertEqual(primes_in_range(1_000_003, 1_000_003), [1_000_003])
        self.assertEqual(primes_in_range(104_729, 104_729), [104_729])

        # Squares and products with repeated factors must remain composite.
        for composite in (49, 121, 1_000_003 * 1_000_003, 999_983 * 999_983):
            with self.subTest(composite=composite):
                self.assertEqual(primes_in_range(composite, composite), [])

    def test_large_integer_upper_bound(self):
        prime = 2**61 - 1
        self.assertTrue(deterministic_is_prime(prime))
        composite_square = (2**31 - 1) ** 2

        self.assertEqual(primes_in_range(prime, prime, segment_size=2), [prime])
        self.assertEqual(
            primes_in_range(composite_square, composite_square, segment_size=3),
            [],
        )

        # Values above the deterministic 64-bit fallback are rejected instead
        # of returning a probabilistic answer.
        large_composite = (10**20 + 7) ** 2
        with self.assertRaises(MemoryError):
            primes_in_range(large_composite, large_composite)

    def test_strong_pseudoprimes_are_not_misclassified(self):
        pseudoprimes = (3_215_031_751, 1_122_004_669_633, 3_825_123_056_546_413_051)
        for composite in pseudoprimes:
            with self.subTest(composite=composite):
                self.assertFalse(deterministic_is_prime(composite))
                self.assertEqual(primes_in_range(composite, composite), [])

        largest_uint64_prime = 18_446_744_073_709_551_557
        self.assertTrue(deterministic_is_prime(largest_uint64_prime))
        self.assertEqual(
            primes_in_range(largest_uint64_prime, largest_uint64_prime),
            [largest_uint64_prime],
        )

    def test_oversized_wide_interval_reports_resource_limit(self):
        huge_low = 10**40
        huge_high = huge_low + 20_000
        with self.assertRaises(MemoryError):
            primes_in_range(huge_low, huge_high)

    def test_segment_boundaries_do_not_omit_or_repeat_primes(self):
        low, high = 999_900, 1_000_200
        expected = [
            value for value in range(low, high + 1) if trial_division_is_prime(value)
        ]
        for segment_size in (1, 2, 3, 7, 16, 31, 64, 128):
            result = primes_in_range(low, high, segment_size=segment_size)
            self.assertEqual(result, expected)
            self.assertEqual(len(result), len(set(result)))

    def test_repeated_calls_are_deterministic_and_stateless(self):
        intervals = [(900, 1_100), (10_000, 10_300), (2, 2), (1_000_000, 1_000_500)]
        first = [primes_in_range(low, high, segment_size=5) for low, high in intervals]
        second = [primes_in_range(low, high, segment_size=5) for low, high in intervals]
        self.assertEqual(first, second)

        # Reversing the call order must produce the same result for each interval.
        for index, (low, high) in enumerate(reversed(intervals)):
            reverse_index = len(intervals) - index - 1
            self.assertEqual(
                primes_in_range(low, high, segment_size=5), first[reverse_index]
            )

    def test_random_intervals_match_exact_trial_division(self):
        rng = random.Random(20261211)
        for _ in range(80):
            high = rng.randint(2, 20_000)
            low = rng.randint(-5, high)
            segment_size = rng.randint(1, 97)
            expected = [
                value
                for value in range(max(2, low), high + 1)
                if trial_division_is_prime(value)
            ]
            self.assertEqual(
                primes_in_range(low, high, segment_size=segment_size), expected
            )

    def test_alias_returns_identical_results(self):
        self.assertIs(segmented_primes, primes_in_range)

    def test_set_view_matches_list_result(self):
        result = primes_in_range(900, 1_100)
        self.assertEqual(prime_set_in_range(900, 1_100), set(result))

    def test_integer_upper_bound_validation(self):
        with self.assertRaises(TypeError):
            primes_in_range(2, 10.0)
        with self.assertRaises(TypeError):
            primes_in_range(True, 10)
        with self.assertRaises(TypeError):
            primes_in_range(2, 10, segment_size=4.0)
        with self.assertRaises(ValueError):
            primes_in_range(2, 10, segment_size=0)


if __name__ == "__main__":
    unittest.main()
