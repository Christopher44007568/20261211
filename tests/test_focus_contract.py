from __future__ import annotations

import math
import random
import unittest

from hard_focus import (
    FocusCase,
    FocusConfig,
    FocalTrainingEngine,
    coerce_cases,
    centralized_reference,
    softmax,
)


def relative_close(actual: float, expected: float, tolerance: float = 1e-6) -> bool:
    if expected == 0.0:
        return abs(actual) <= 1e-12
    return abs(actual - expected) <= tolerance * abs(expected)


class FocusContractTest(unittest.TestCase):
    def setUp(self) -> None:
        self.config = FocusConfig()
        self.engine = FocalTrainingEngine(self.config)
        self.cases = (
            FocusCase("easy-head", 0, (5.2, -4.0, 1.0, 0.0), 1.0, "node-2"),
            FocusCase("high-confidence-error", 1, (-5.0, 2.0, 5.8, 0.5), 1.0, "node-0"),
            FocusCase("long-tail-only", 2, (3.0, 4.2, -4.5, 0.2), 2.0, "node-3"),
            FocusCase("second-head", 0, (4.5, -3.0, 0.2, -0.5), 0.5, "node-1"),
            FocusCase("zero-weight", 0, (1.0, 0.0, -1.0, 0.0), 0.0, "node-1"),
            FocusCase("high-confidence-error", 1, (-5.0, 2.0, 5.8, 0.5), 1.0, "node-4"),
        )
        self.class_count = 4

    def test_empty_class_remains_explicit_and_long_tail_survives(self) -> None:
        report = self.engine.evaluate(self.cases, self.class_count)
        empty = report.class_stats[3]
        self.assertTrue(empty.empty)
        self.assertIsNone(empty.alpha)
        self.assertEqual(empty.unique_cases, 0)
        self.assertEqual(report.class_stats[2].unique_cases, 1)
        self.assertGreater(report.class_stats[2].alpha or 0.0, report.class_stats[0].alpha or 0.0)
        self.assertEqual(report.class_objectives[3], 0.0)
        self.assertTrue(all(value == 0.0 for value in report.class_gradients[3]))

    def test_duplicate_case_is_counted_but_not_reweighted(self) -> None:
        report = self.engine.evaluate(self.cases, self.class_count)
        self.assertEqual(report.unique_cases, 5)
        self.assertEqual(report.duplicate_cases, 1)
        duplicate_id_count = sum(
            1 for item in report.contributions if item.case_id == "high-confidence-error"
        )
        self.assertEqual(duplicate_id_count, 1)

        no_duplicate = self.cases[:-1]
        baseline = self.engine.evaluate(no_duplicate, self.class_count)
        self.assertEqual(report.total_base_weight, baseline.total_base_weight)
        self.assertEqual(report.total_effective_weight, baseline.total_effective_weight)
        self.assertEqual(report.objective, baseline.objective)

    def test_high_confidence_misclassification_is_retained(self) -> None:
        report = self.engine.evaluate(self.cases, self.class_count)
        hard_case = next(
            item for item in report.contributions if item.case_id == "high-confidence-error"
        )
        self.assertLess(hard_case.true_probability, 0.025)
        self.assertGreater(hard_case.hard_weight, 0.95)
        self.assertGreater(hard_case.effective_weight, 0.95)
        self.assertIn("high-confidence-error", [item.case_id for item in report.contributions])

    def test_chunking_reordering_and_tail_share_global_normalization(self) -> None:
        reference = centralized_reference(self.cases, self.class_count, self.config)
        full = self.engine.evaluate(self.cases, self.class_count)
        chunks = self.engine.evaluate_chunks(self.cases, self.class_count, [2, 1, 1, 1])
        reordered_cases = tuple(reversed(self.cases))
        reordered = self.engine.evaluate_chunks(reordered_cases, self.class_count, [1, 1, 1, 1, 1])

        for report in (full, chunks, reordered):
            self.assertTrue(relative_close(report.objective, reference.objective))
            self.assertTrue(
                relative_close(report.total_base_weight, reference.total_base_weight)
            )
            self.assertTrue(
                relative_close(
                    report.total_effective_weight, reference.total_effective_weight
                )
            )
            for actual, expected in zip(report.class_objectives, reference.class_objectives):
                self.assertTrue(relative_close(actual, expected))
            for actual_row, expected_row in zip(report.class_gradients, reference.class_gradients):
                for actual, expected in zip(actual_row, expected_row):
                    self.assertTrue(relative_close(actual, expected))

        self.assertEqual(chunks.total_base_weight, full.total_base_weight)
        self.assertEqual(reordered.total_base_weight, full.total_base_weight)

    def test_randomized_parity_is_under_one_millionth_relative_error(self) -> None:
        rng = random.Random(50080)
        for _ in range(40):
            class_count = rng.randint(3, 8)
            case_count = rng.randint(20, 120)
            cases = []
            for index in range(case_count):
                label = min(class_count - 2, int(rng.random() ** 2.0 * (class_count - 1)))
                logits = tuple(rng.uniform(-5.0, 5.0) for _ in range(class_count))
                cases.append(
                    FocusCase(
                        f"case-{index}",
                        label,
                        logits,
                        rng.choice((0.0, 0.5, 1.0, 1.0, 2.0)),
                        f"node-{rng.randrange(6)}",
                    )
                )
            cases.extend(rng.sample(cases, rng.randrange(0, 8)))
            rng.shuffle(cases)

            reference = centralized_reference(cases, class_count, self.config)
            chunk_sizes = [rng.randint(1, 7) for _ in range((len(cases) // 8) + 1)]
            scale = sum(chunk_sizes)
            chunk_sizes = [max(1, size * reference.unique_cases // scale) for size in chunk_sizes]
            difference = reference.unique_cases - sum(chunk_sizes)
            chunk_sizes[-1] += difference
            report = self.engine.evaluate_chunks(cases, class_count, chunk_sizes)

            self.assertTrue(
                relative_close(report.objective, reference.objective, 1e-10),
                (report.objective, reference.objective),
            )
            for actual_row, expected_row in zip(report.class_gradients, reference.class_gradients):
                for actual, expected in zip(actual_row, expected_row):
                    self.assertTrue(relative_close(actual, expected, 1e-9))

    def test_analytic_gradient_matches_finite_difference(self) -> None:
        case = FocusCase("finite-diff", 1, (0.2, -0.4, 1.1), 1.0)
        plan, _, _, _ = self.engine.plan_for((case,), 3)
        contribution = self.engine.evaluate((case,), 3).contributions[0]
        probabilities = softmax(case.logits)
        epsilon = 1e-7

        for class_id in range(3):
            perturbed = []
            for sign in (-1.0, 1.0):
                logits = list(case.logits)
                logits[class_id] += sign * epsilon
                shifted = FocusCase(case.case_id, case.label, tuple(logits))
                shifted_plan, _, _, _ = self.engine.plan_for((shifted,), 3)
                shifted_case = self.engine.evaluate((shifted,), 3).contributions[0]
                perturbed.append(shifted_case.loss)
            numeric_gradient = (perturbed[1] - perturbed[0]) / (2.0 * epsilon)
            self.assertTrue(
                math.isclose(
                    contribution.gradient[class_id],
                    numeric_gradient,
                    rel_tol=1e-6,
                    abs_tol=1e-8,
                ),
                (class_id, contribution.gradient[class_id], numeric_gradient, probabilities),
            )

    def test_empty_input_and_zero_weights_have_defined_zero_state(self) -> None:
        report = self.engine.evaluate((), 3)
        self.assertEqual(report.objective, 0.0)
        self.assertEqual(report.unique_cases, 0)
        self.assertTrue(all(stat.empty for stat in report.class_stats))

        zero_weight = FocusCase("zero", 0, (1.0, 0.0, -1.0), 0.0)
        zero_report = self.engine.evaluate((zero_weight,), 3)
        self.assertEqual(zero_report.objective, 0.0)
        self.assertEqual(zero_report.total_base_weight, 0.0)
        self.assertEqual(zero_report.total_effective_weight, 0.0)

    def test_certain_prediction_has_zero_gradient_without_division(self) -> None:
        certain = FocusCase("certain", 0, (100.0, 0.0, -100.0))
        report = self.engine.evaluate((certain,), 3)
        reference = centralized_reference((certain,), 3, self.config)
        self.assertTrue(all(value == 0.0 for value in report.class_gradients[0]))
        self.assertTrue(
            all(
                abs(value) <= 1e-120
                for row in reference.class_gradients
                for value in row
            )
        )

    def test_single_class_cross_entropy_is_defined_for_zero_gamma(self) -> None:
        config = FocusConfig(focal_gamma=0.0)
        single = FocusCase("single", 0, (0.0,))
        reference = centralized_reference((single,), 1, config)
        report = FocalTrainingEngine(config).evaluate((single,), 1)
        self.assertEqual(reference.objective, 0.0)
        self.assertEqual(report.objective, 0.0)
        self.assertEqual(report.class_gradients, ((0.0,),))

    def test_invalid_chunk_plan_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.engine.evaluate_chunks(self.cases, self.class_count, [1, 1])

    def test_mapping_aliases_and_node_reordering_are_supported(self) -> None:
        records = [
            {
                "id": "mapping-case",
                "target": 0,
                "scores": [1.0, 0.0, -0.5],
                "w": 1.25,
                "worker": "tail-node",
            }
        ]
        mapped = coerce_cases(records)
        self.assertEqual(mapped[0].case_id, "mapping-case")
        self.assertEqual(mapped[0].label, 0)
        self.assertEqual(mapped[0].sample_weight, 1.25)
        self.assertEqual(mapped[0].node_id, "tail-node")

        report = self.engine.evaluate(mapped, 3)
        self.assertEqual(report.contributions[0].node_id, "tail-node")
        reordered = tuple(reversed(mapped))
        reordered_report = self.engine.evaluate(reordered, 3)
        self.assertEqual(report.objective, reordered_report.objective)
        self.assertEqual(report.class_gradients, reordered_report.class_gradients)

    def test_tail_batch_uses_same_denominator_as_full_batch(self) -> None:
        reference = centralized_reference(self.cases, self.class_count, self.config)
        tail_only = self.engine.evaluate_chunks(
            self.cases,
            self.class_count,
            [1, 1, 1, 1, 1],
        )
        self.assertEqual(
            tail_only.total_base_weight,
            reference.total_base_weight,
        )
        self.assertTrue(
            relative_close(tail_only.objective, reference.objective),
        )


if __name__ == "__main__":
    unittest.main()
