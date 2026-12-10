import json
import math
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from huber import HuberError, fit, fit_shards, reference_fit
from huber._native import HuberOptionsStruct, HuberResultStruct

ROOT = Path(__file__).resolve().parents[1]


def close_enough(actual: float, expected: float, tolerance: float = 1e-9) -> bool:
    if not math.isfinite(actual) or not math.isfinite(expected):
        return actual == expected
    return abs(actual - expected) <= tolerance * max(
        1.0, abs(actual), abs(expected)
    )


class HuberCoreTests(unittest.TestCase):
    def assert_matches_reference(self, values, weights=None, **kwargs):
        native = fit(values, weights, tolerance=1e-15, **kwargs)
        reference = reference_fit(values, weights, tolerance=1e-15, **kwargs)
        for field in (
            "location",
            "scale",
            "mad_scale",
            "fallback_scale",
            "objective_sum",
            "objective_mean",
            "robust_se",
            "interval_low",
            "interval_high",
            "center_quantile",
        ):
            with self.subTest(field=field):
                self.assertTrue(
                    close_enough(
                        getattr(native, field),
                        getattr(reference, field),
                        tolerance=2e-10,
                    ),
                    msg=(
                        f"{field}: native={getattr(native, field)!r} "
                        f"reference={getattr(reference, field)!r}"
                    ),
                )
        self.assertLessEqual(abs(native.iterations - reference.iterations), 3)
        self.assertEqual(native.converged, reference.converged)
        self.assertEqual(native.zero_scale, reference.zero_scale)
        self.assertEqual(native.used_fallback_scale, reference.used_fallback_scale)
        return native, reference

    def test_known_symmetric_sample(self):
        result, reference = self.assert_matches_reference([1, 2, 3, 4, 5])
        self.assertAlmostEqual(result.location, 3.0, places=12)
        self.assertAlmostEqual(result.scale, 1.482602218505602, places=12)
        self.assertAlmostEqual(result.objective_mean, 0.4549332558348984, places=12)
        self.assertTrue(result.converged)
        self.assertFalse(result.zero_scale)
        self.assertAlmostEqual(result.interval_low, 0.938890851471203, places=10)
        self.assertAlmostEqual(result.interval_high, 5.061109148528797, places=10)
        self.assertEqual(reference.location, 3.0)

    def test_high_outlier_ratio_stays_in_central_range(self):
        values = list(range(20)) + [10_000.0]
        result = fit(values, tolerance=1e-15)
        self.assertTrue(result.converged)
        self.assertGreater(result.location, 9.0)
        self.assertLess(result.location, 11.0)
        self.assertLess(result.location, sum(values) / len(values))
        self.assertAlmostEqual(result.scale, 7.41301109252801, places=10)
        self.assert_matches_reference(values)

    def test_affine_transformation_contract(self):
        rng = random.Random(50074)
        values = [rng.gauss(3.0, 2.0) for _ in range(300)]
        values += [rng.choice([-50.0, 75.0, 1000.0]) for _ in range(45)]
        weights = [rng.choice([0.5, 1.0, 2.0, 5.0]) for _ in values]

        base = fit(values, weights, tolerance=1e-14)
        shift = 12_345.6789
        shifted = fit([value + shift for value in values], weights,
                      tolerance=1e-14)
        self.assertAlmostEqual(shifted.location, base.location + shift, delta=1e-7)
        self.assertAlmostEqual(shifted.scale, base.scale, delta=1e-10)

        scale_factor = -3.25
        scaled = fit([scale_factor * value for value in values], weights,
                     tolerance=1e-14)
        self.assertAlmostEqual(
            scaled.location, scale_factor * base.location, delta=1e-6
        )
        self.assertAlmostEqual(
            scaled.scale, abs(scale_factor) * base.scale, delta=1e-8
        )

        affine_factor = 2.5
        affine_shift = -900.25
        affine = fit(
            [affine_factor * value + affine_shift for value in values],
            weights,
            tolerance=1e-14,
        )
        self.assertAlmostEqual(
            affine.location,
            affine_factor * base.location + affine_shift,
            delta=1e-6,
        )
        self.assertAlmostEqual(
            affine.scale, affine_factor * base.scale, delta=1e-8
        )

    def test_shard_boundaries_order_and_reference(self):
        rng = random.Random(74074)
        values = []
        weights = []
        for index in range(20_000):
            if index % 17 == 0:
                values.append(float(index % 5))  # repeated values
            elif rng.random() < 0.18:
                values.append(rng.choice([-100.0, 80.0, 1000.0]))
            else:
                values.append(rng.gauss(0.0, 1.0))
            weights.append(rng.choice([0.25, 0.5, 1.0, 2.0, 10.0]))

        whole = fit(values, weights, tolerance=1e-15)
        cuts = [1, 2, 3, 7, 100, 999, 4096, 12000, 19999]
        shards = []
        start = 0
        for cut in cuts:
            shards.append((values[start:cut], weights[start:cut]))
            start = cut
        shards.append((values[start:], weights[start:]))

        split = fit_shards(shards, tolerance=1e-15)
        self.assertEqual(split.location, whole.location)
        self.assertEqual(split.scale, whole.scale)
        self.assertEqual(split.objective_sum, whole.objective_sum)
        self.assertEqual(split.interval_low, whole.interval_low)
        self.assertEqual(split.interval_high, whole.interval_high)

        reversed_shards = list(reversed(shards))
        reversed_result = fit_shards(reversed_shards, tolerance=1e-15)
        self.assertEqual(reversed_result.location, whole.location)
        self.assertEqual(reversed_result.scale, whole.scale)

        self.assert_matches_reference(values, weights)

    def test_weights_are_multiplicative_and_duplicates_aggregate(self):
        dominant = fit([0.0, 10.0], [0.1, 0.9], tolerance=1e-15)
        self.assertAlmostEqual(dominant.location, 10.0, places=10)
        self.assertTrue(dominant.used_fallback_scale)

        fractional = fit([0.0, 4.0, 10.0], [0.2, 0.3, 0.5],
                         tolerance=1e-15)
        self.assertGreater(fractional.location, 5.0)
        self.assertLess(fractional.location, 8.0)
        self.assert_matches_reference(
            [0.0, 4.0, 10.0], [0.2, 0.3, 0.5]
        )

        separated = fit([0.0, 0.0, 10.0], [0.2, 0.3, 0.5], tolerance=1e-15)
        aggregated = fit([0.0, 10.0], [0.5, 0.5], tolerance=1e-15)
        self.assertEqual(separated.location, aggregated.location)
        self.assertEqual(separated.scale, aggregated.scale)
        self.assertEqual(separated.objective_sum, aggregated.objective_sum)
        balanced = fit([0.0, 10.0], [0.5, 0.5], tolerance=1e-15)
        self.assertAlmostEqual(balanced.location, 5.0, places=12)
        self.assertAlmostEqual(balanced.scale, 7.41301109252801, places=10)
        self.assert_matches_reference([0.0, 10.0], [0.5, 0.5])

        dominant_weight = fit([0.0, 10.0], [100.0, 1.0], tolerance=1e-15)
        self.assertLess(abs(dominant_weight.location), 1e-6)
        self.assertTrue(dominant_weight.used_fallback_scale)

    def test_zero_scale_constant_and_duplicate_atom(self):
        constant = fit([7.0] * 20)
        self.assertEqual(constant.location, 7.0)
        self.assertEqual(constant.scale, 0.0)
        self.assertEqual(constant.objective_sum, 0.0)
        self.assertEqual(constant.interval, (7.0, 7.0))
        self.assertTrue(constant.zero_scale)
        self.assert_matches_reference([7.0] * 20)

        atom_with_outliers = [0.0] * 55 + [1000.0] * 45
        result = fit(atom_with_outliers, tolerance=1e-15, max_iterations=500)
        self.assertTrue(result.converged)
        self.assertLess(abs(result.location), 1e-6)
        self.assertTrue(result.used_fallback_scale)
        self.assertFalse(result.zero_scale)
        self.assertTrue(math.isfinite(result.scale))
        self.assert_matches_reference(
            atom_with_outliers, max_iterations=500
        )

    def test_extreme_weights_remain_finite(self):
        for extreme_weight in (1e300, sys.float_info.max):
            result = fit(
                [1.0, 2.0, 3.0],
                [extreme_weight, 1.0, 1.0],
                tolerance=1e-15,
            )
            self.assertTrue(math.isfinite(result.location))
            self.assertTrue(math.isfinite(result.scale))
            self.assertTrue(math.isfinite(result.objective_sum))
            self.assertTrue(math.isfinite(result.interval_low))
            self.assertTrue(math.isfinite(result.interval_high))
            self.assertEqual(result.location, 1.0)
            reference = reference_fit(
                [1.0, 2.0, 3.0],
                [extreme_weight, 1.0, 1.0],
                tolerance=1e-15,
                max_iterations=500,
            )
            self.assertTrue(
                close_enough(result.location, reference.location, 1e-12)
            )
            self.assertTrue(
                close_enough(result.scale, reference.scale, 1e-12)
            )
            self.assertTrue(
                close_enough(
                    result.objective_sum, reference.objective_sum, 1e-9
                )
            )

    def test_invalid_and_empty_inputs(self):
        with self.assertRaises(HuberError) as context:
            fit([])
        self.assertEqual(context.exception.status, 1)

        with self.assertRaises(HuberError) as context:
            fit([1.0, 2.0], [0.0, 0.0])
        self.assertEqual(context.exception.status, 3)

        for bad_values in ([1.0, math.nan], [1.0, math.inf]):
            with self.assertRaises(HuberError):
                fit(bad_values)

        with self.assertRaises(HuberError):
            fit([1.0, 2.0], [1.0, -0.1])

        with self.assertRaises(ValueError):
            fit([1.0, 2.0], [1.0])

    def test_randomized_parity_matrix(self):
        rng = random.Random(20261211)
        for case_index in range(120):
            size = rng.randint(1, 180)
            contamination = rng.random() < 0.45
            values = []
            for _ in range(size):
                if contamination and rng.random() < rng.uniform(0.05, 0.45):
                    values.append(rng.choice([-1000.0, -50.0, 50.0, 1000.0]))
                else:
                    values.append(rng.gauss(rng.uniform(-5, 5),
                                            rng.uniform(0.2, 3.0)))
            weights = None
            if rng.random() < 0.8:
                weights = [
                    rng.choice([0.0, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0])
                    for _ in range(size)
                ]
                if all(weight == 0.0 for weight in weights):
                    weights[0] = 1.0
            kwargs = {
                "tuning": rng.choice([1.0, 1.345, 1.8, 2.5]),
                "confidence": rng.choice([0.90, 0.95, 0.99]),
                "quantile_rule": rng.choice(["boundary", "lower"]),
            }
            native, reference = self.assert_matches_reference(
                values, weights, **kwargs
            )
            self.assertTrue(native.converged)

    def test_fixed_abi_layout(self):
        self.assertEqual(ctypes_size(HuberOptionsStruct), 48)
        self.assertEqual(ctypes_size(HuberResultStruct), 416)

    def test_cli_csv_shards(self):
        with tempfile.TemporaryDirectory() as directory:
            directory_path = Path(directory)
            first = directory_path / "shard_a.csv"
            second = directory_path / "shard_b.tsv"
            first.write_text("x,w\n1,1\n2,1\n3,1\n", encoding="utf-8")
            second.write_text("value\tweight\n4\t1\n5\t1\n", encoding="utf-8")
            completed = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "huber",
                    "fit",
                    str(first),
                    str(second),
                    "--format",
                    "json",
                ],
                cwd=ROOT,
                env={**__import__("os").environ, "PYTHONPATH": str(ROOT)},
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            payload = json.loads(completed.stdout)
            expected = fit_shards([
                ([1.0, 2.0, 3.0], [1.0, 1.0, 1.0]),
                ([4.0, 5.0], [1.0, 1.0]),
            ])
            self.assertAlmostEqual(payload["location"], expected.location)
            self.assertAlmostEqual(payload["scale"], expected.scale)
            self.assertIn("interval", payload)


def ctypes_size(structure_type) -> int:
    import ctypes

    return ctypes.sizeof(structure_type)


if __name__ == "__main__":
    unittest.main()
