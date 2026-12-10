from __future__ import annotations

import math
import random
import sys
import unittest
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tolerance_interval.core import (  # noqa: E402
    ToleranceAccumulator,
    ToleranceIntervalError,
    exact_confidence_ranks,
    fixed_coverage_ranks,
    tolerance_interval,
)
from tolerance_interval.beta import two_sided_rank_confidence  # noqa: E402


def reference_fixed(values, coverage: str, rule: str = "symmetric_offsets"):
    ordered = sorted(values)
    n = len(ordered)
    if n == 0:
        return None
    p = Fraction(coverage)
    if rule == "symmetric_offsets":
        offset = math.floor(((1 - p) * n) / 2)
        offset = max(0, min(offset, (n - 1) // 2))
        lower_rank = offset + 1
        upper_rank = n - offset
    else:
        retained = math.ceil(p * n)
        leftover = n - retained
        lower_excluded = leftover // 2
        upper_excluded = leftover - lower_excluded
        lower_rank = lower_excluded + 1
        upper_rank = n - upper_excluded
    return ordered[lower_rank - 1], ordered[upper_rank - 1], lower_rank, upper_rank


class FixedRankReferenceTests(unittest.TestCase):
    def test_hand_computed_tie_boundaries(self):
        values = [1, 2, 2, 2, 3, 4]
        result = tolerance_interval(values, "0.9")
        self.assertEqual((result.lower_rank, result.upper_rank), (1, 6))
        self.assertEqual((result.lower, result.upper), (1, 4))

        # n=100 and p=0.9 give k=floor(0.1*100/2)=5.
        values = list(range(100))
        result = tolerance_interval(values, "0.9")
        self.assertEqual((result.lower_rank, result.upper_rank), (6, 95))
        self.assertEqual((result.lower, result.upper), (5, 94))
        self.assertEqual(result.nominal_rank_coverage, 0.9)

        # p=0.95, n=100 gives k=floor(0.05*100/2)=2.
        result = tolerance_interval(list(range(100)), "0.95")
        self.assertEqual((result.lower_rank, result.upper_rank), (3, 98))
        self.assertEqual((result.lower, result.upper), (2, 97))

    def test_boundary_rank_inside_duplicate_group(self):
        # Sorted multiset: ranks 1..4 are 7, rank 5 is 8, ranks 6..8 are 9.
        values = [9, 7, 8, 7, 9, 7, 7, 9]
        result = tolerance_interval(values, "0.75")
        # Exact decimal k=floor((1-.75)*8/2)=1: target ranks 2 and 7.
        self.assertEqual((result.lower_rank, result.upper_rank), (2, 7))
        self.assertEqual(result.lower, 7)
        self.assertEqual(result.upper, 9)
        self.assertEqual(
            (result.lower_boundary.group_start_rank,
             result.lower_boundary.group_end_rank,
             result.lower_boundary.tie_count),
            (1, 4, 4),
        )
        self.assertEqual(
            (result.upper_boundary.group_start_rank,
             result.upper_boundary.group_end_rank,
             result.upper_boundary.tie_count),
            (6, 8, 3),
        )
        # Inclusive interval retains every member of both equal boundary groups.
        self.assertEqual(result.included_count, 8)
        self.assertEqual(result.strict_below_count, 0)
        self.assertEqual(result.strict_above_count, 0)

    def test_empty_and_minimal_samples_are_explicit(self):
        empty = tolerance_interval([], 0.95)
        self.assertEqual(empty.status, "empty")
        self.assertIsNone(empty.lower)
        self.assertIsNone(empty.upper)
        with self.assertRaises(Exception):
            tuple(empty)

        one = tolerance_interval([42], 0.99)
        self.assertEqual(one.status, "ok")
        self.assertEqual((one.lower, one.upper), (42, 42))
        self.assertEqual((one.lower_rank, one.upper_rank), (1, 1))

        two = tolerance_interval([2, 1], 0.99)
        self.assertEqual((two.lower, two.upper), (1, 2))
        self.assertEqual((two.lower_rank, two.upper_rank), (1, 2))

        all_equal = tolerance_interval([5] * 17, 0.95)
        self.assertEqual((all_equal.lower, all_equal.upper), (5, 5))
        self.assertEqual(all_equal.distinct_count, 1)
        self.assertEqual(all_equal.included_count, 17)
        self.assertEqual(all_equal.lower_boundary.tie_count, 17)

    def test_random_parity_with_independent_sorted_reference(self):
        rng = random.Random(50071)
        coverages = ["0.5", "0.6", "0.75", "0.8", "0.9", "0.95", "0.99"]
        for case in range(240):
            n = rng.randint(1, 90)
            coverage = rng.choice(coverages)
            style = case % 4
            if style == 0:
                values = [rng.randint(0, 12) for _ in range(n)]
            elif style == 1:
                values = [rng.randint(-10**6, 10**6) for _ in range(n)]
            elif style == 2:
                values = [rng.random() * 1000 for _ in range(n)]
            else:
                values = [float(rng.randint(-20, 20)) for _ in range(n)]

            for rule in ("symmetric_offsets", "central_count"):
                result = tolerance_interval(values, coverage, rank_rule=rule)
                expected = reference_fixed(values, coverage, rule)
                self.assertIsNotNone(expected)
                exp_low, exp_high, exp_lr, exp_ur = expected
                self.assertEqual(result.lower, exp_low)
                self.assertEqual(result.upper, exp_high)
                self.assertEqual(result.lower_rank, exp_lr)
                self.assertEqual(result.upper_rank, exp_ur)
                self.assertIn(result.lower, values)
                self.assertIn(result.upper, values)
                naive_included = sum(
                    1 for value in values
                    if result.lower <= value <= result.upper
                )
                self.assertEqual(result.included_count, naive_included)
                self.assertAlmostEqual(
                    result.inclusive_coverage, naive_included / n, places=15
                )

    def test_input_permutation_does_not_change_result(self):
        base = [
            10, -3, 10, 0, 7, 7, 100, -100, 7, 2, 2, 10,
            0, 7, 99, 99, 2, 1, 1, 7,
        ]
        reference = tolerance_interval(base, "0.875")
        for seed in range(30):
            shuffled = base[:]
            random.Random(seed).shuffle(shuffled)
            result = tolerance_interval(shuffled, "0.875")
            self.assertEqual(result.to_dict(), reference.to_dict())

    def test_affine_transform_preserves_order_and_coverage(self):
        values = [
            -100, -7, -7, -1, 0, 0, 0, 3, 3, 8, 19, 42,
            42, 42, 1000,
        ]
        original = tolerance_interval(values, "0.9")
        scale, shift = 3, 11
        transformed = [scale * x + shift for x in values]
        moved = tolerance_interval(transformed, "0.9")
        self.assertEqual(moved.lower, scale * original.lower + shift)
        self.assertEqual(moved.upper, scale * original.upper + shift)
        self.assertEqual(moved.lower_rank, original.lower_rank)
        self.assertEqual(moved.upper_rank, original.upper_rank)
        self.assertEqual(moved.included_count, original.included_count)

        negative = [-2 * x + 5 for x in values]
        reversed_interval = tolerance_interval(negative, "0.9")
        self.assertEqual(reversed_interval.lower, -2 * original.upper + 5)
        self.assertEqual(reversed_interval.upper, -2 * original.lower + 5)

    def test_extreme_and_infinite_tails_are_retained(self):
        values = [-10**300, -2, -1, 0, 1, 2, 10**300]
        result = tolerance_interval(values, 0.9)
        self.assertEqual(result.lower, -10**300)
        self.assertEqual(result.upper, 10**300)

        infinite = [math.inf, 1, 2, -math.inf, 3]
        result = tolerance_interval(infinite, 0.95)
        self.assertEqual(result.lower, -math.inf)
        self.assertEqual(result.upper, math.inf)

    def test_state_grows_only_with_distinct_values_and_shards_merge(self):
        shard_a = [1, 2, 2, 3, 3, 3]
        shard_b = [3, 4, 4, 4, 5]
        shard_c = [2, 5, 5, 6]
        full = shard_a + shard_b + shard_c
        expected = tolerance_interval(full, 0.92)

        accumulators = []
        for shard in (shard_a, shard_b, shard_c):
            acc = ToleranceAccumulator("0.92")
            acc.add_many(shard)
            accumulators.append(acc)
            self.assertEqual(acc.distinct_count, len(set(shard)))

        merged = ToleranceAccumulator("0.92")
        for acc in reversed(accumulators):
            merged.merge(acc)
        result = merged.result()
        self.assertEqual(result.to_dict(), expected.to_dict())
        self.assertEqual(merged.distinct_count, len(set(full)))
        self.assertEqual(merged.total, len(full))

        # Merging is commutative and associative at the frequency-count level.
        other_order = ToleranceAccumulator("0.92")
        other_order.merge(accumulators[2]).merge(accumulators[0]).merge(
            accumulators[1]
        )
        self.assertEqual(other_order.result().to_dict(), expected.to_dict())


class ExactConfidenceTests(unittest.TestCase):
    def test_beta_matches_integer_binomial_tail(self):
        for n, r, p in [(10, 1, 0.9), (20, 1, 0.95), (50, 2, 0.9),
                        (100, 3, 0.95), (37, 4, 0.8)]:
            beta_value = two_sided_rank_confidence(n, r, p)
            direct = sum(
                math.comb(n, j) * (1 - p) ** j * p ** (n - j)
                for j in range(2 * r, n + 1)
            )
            self.assertAlmostEqual(beta_value, direct, places=12)

    def test_known_minimum_sample_thresholds(self):
        ranks_92 = exact_confidence_ranks(92, 0.95, 0.95)
        self.assertEqual(ranks_92[0], 1)
        self.assertFalse(ranks_92[2]["feasible"])

        ranks_93 = exact_confidence_ranks(93, 0.95, 0.95)
        self.assertEqual(ranks_93[:2], (1, 93))
        self.assertTrue(ranks_93[2]["feasible"])
        self.assertGreaterEqual(ranks_93[2]["achieved_confidence"], 0.95)

        ranks_46 = exact_confidence_ranks(46, 0.90, 0.95)
        self.assertEqual(ranks_46[:2], (1, 46))
        self.assertTrue(ranks_46[2]["feasible"])

    def test_confidence_rank_result_matches_direct_sort(self):
        values = [random.Random(11).random() * 1000 for _ in range(500)]
        result = tolerance_interval(values, 0.9, confidence=0.95)
        ordered = sorted(values)
        self.assertEqual(result.lower, ordered[result.lower_rank - 1])
        self.assertEqual(result.upper, ordered[result.upper_rank - 1])
        self.assertGreaterEqual(result.achieved_confidence, 0.95 - 1e-12)

    def test_one_sided_lower_confidence_threshold(self):
        ranks = exact_confidence_ranks(59, 0.95, 0.95, side="lower")
        self.assertEqual(ranks[0], 1)
        self.assertTrue(ranks[2]["feasible"])

        result = tolerance_interval(
            list(range(100)), 0.95, confidence=0.95, side="lower"
        )
        self.assertIsNone(result.upper)
        self.assertIsNone(result.upper_rank)
        self.assertEqual(result.lower_rank, 2)
        self.assertEqual(result.lower, 1)
        self.assertGreaterEqual(result.achieved_confidence, 0.95)
        self.assertEqual(result.included_count, 99)

        with self.assertRaises(ToleranceIntervalError):
            tolerance_interval([1, 2, 3], 0.95, side="lower")

    def test_invalid_arguments(self):
        with self.assertRaises(ToleranceIntervalError):
            tolerance_interval([1, 2], 0)
        with self.assertRaises(ToleranceIntervalError):
            tolerance_interval([1, 2], 1.2)
        with self.assertRaises(ToleranceIntervalError):
            exact_confidence_ranks(10, 0.95, 1.0)
        with self.assertRaises(ToleranceIntervalError):
            fixed_coverage_ranks(0, 0.95)


if __name__ == "__main__":
    unittest.main(verbosity=2)
