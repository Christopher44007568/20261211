import math
import random
import unittest
from collections import defaultdict

from group_equal_opportunity import (
    EqualOpportunityMetric,
    GroupEqualOpportunity,
    GroupTypeError,
    InvalidLabelError,
    MissingGroupError,
    analyze_records,
)


def batch_reference(records):
    cells = defaultdict(lambda: [0, 0, 0, 0])
    for group, actual, prediction in records:
        cells[group][(actual << 1) | prediction] += 1

    result = {}
    for group, cell in cells.items():
        tn, fp, fn, tp = cell
        result[group] = {
            "tpr": tp / (tp + fn) if tp + fn else None,
            "fpr": fp / (fp + tn) if fp + tn else None,
            "cell": cell,
        }
    return result


class EqualOpportunityTest(unittest.TestCase):
    def test_public_metric_alias_matches_main_class(self):
        self.assertIs(EqualOpportunityMetric, GroupEqualOpportunity)

    def test_rates_and_gaps_match_full_batch_reference(self):
        rng = random.Random(20261211)
        groups = ("A", "B", "C", "D")
        records = [
            (
                rng.choice(groups),
                rng.choices((0, 1), weights=(7, 3))[0],
                rng.choices((0, 1), weights=(4, 6))[0],
            )
            for _ in range(5000)
        ]

        calculator = GroupEqualOpportunity()
        shards = [records[index:index + 137] for index in range(0, len(records), 137)]
        rng.shuffle(shards)
        for shard in shards:
            rng.shuffle(shard)
            calculator.update(shard)

        report = calculator.result()
        reference = batch_reference(records)
        self.assertEqual(len(report["groups"]), len(reference))

        for group_report in report["groups"]:
            group = group_report["group"]
            expected = reference[group]
            if expected["tpr"] is None:
                self.assertIsNone(group_report["true_positive_rate"])
            else:
                self.assertTrue(math.isclose(group_report["true_positive_rate"], expected["tpr"], abs_tol=1e-10))
            if expected["fpr"] is None:
                self.assertIsNone(group_report["false_positive_rate"])
            else:
                self.assertTrue(math.isclose(group_report["false_positive_rate"], expected["fpr"], abs_tol=1e-10))
            self.assertEqual(group_report["counts"]["true_negative"], expected["cell"][0])
            self.assertEqual(group_report["counts"]["false_positive"], expected["cell"][1])
            self.assertEqual(group_report["counts"]["false_negative"], expected["cell"][2])
            self.assertEqual(group_report["counts"]["true_positive"], expected["cell"][3])

        tpr_values = [value["tpr"] for value in reference.values() if value["tpr"] is not None]
        fpr_values = [value["fpr"] for value in reference.values() if value["fpr"] is not None]
        self.assertTrue(math.isclose(
            report["tpr_gap"], max(tpr_values) - min(tpr_values), abs_tol=1e-10
        ))
        self.assertTrue(math.isclose(
            report["fpr_gap"], max(fpr_values) - min(fpr_values), abs_tol=1e-10
        ))
        self.assertTrue(math.isclose(
            report["max_gap"],
            max(report["tpr_gap"], report["fpr_gap"]),
            abs_tol=1e-10,
        ))

    def test_duplicate_records_are_counted_as_independent_observations(self):
        records = [("A", 1, 1), ("A", 1, 1), ("A", 0, 0), ("A", 0, 0)]
        report = analyze_records(records)
        self.assertEqual(report["record_count"], 4)
        self.assertEqual(report["groups"][0]["counts"]["true_positive"], 2)
        self.assertEqual(report["groups"][0]["counts"]["true_negative"], 2)

    def test_zero_positive_and_zero_negative_have_explicit_status(self):
        report = analyze_records([
            ("only_negative", 0, 1),
            ("only_negative", 0, 0),
            ("only_positive", 1, 1),
        ])
        by_group = {item["group"]: item for item in report["groups"]}

        self.assertIsNone(by_group["only_negative"]["true_positive_rate"])
        self.assertEqual(by_group["only_negative"]["status"], "zero_positive")
        self.assertEqual(
            by_group["only_negative"]["undefined_denominators"],
            ["true_positive_rate"],
        )
        self.assertIsNone(by_group["only_positive"]["false_positive_rate"])
        self.assertEqual(by_group["only_positive"]["status"], "zero_negative")
        self.assertIsNone(report["max_gap"])
        self.assertEqual(report["gap_status"]["max_gap"], "undefined_max_gap")

    def test_max_gap_uses_available_rate_when_other_rate_has_empty_denominator(self):
        report = analyze_records([
            ("zero-negative-a", 1, 1),
            ("zero-negative-b", 1, 0),
            ("complete", 1, 1),
            ("complete", 0, 1),
        ])
        self.assertIsNone(report["fpr_gap"])
        self.assertEqual(report["tpr_gap"], 1.0)
        self.assertEqual(report["max_gap"], 1.0)
        self.assertEqual(report["gap_status"]["false_positive_rate"], "undefined_false_positive_rate_gap")
        self.assertEqual(report["gap_status"]["max_gap"], "ok")

    def test_empty_group_is_not_created_by_default_values(self):
        calculator = GroupEqualOpportunity()
        calculator.update([])
        report = calculator.result()
        self.assertEqual(report["groups"], [])
        self.assertEqual(report["group_count"], 0)
        self.assertIsNone(report["max_gap"])

    def test_missing_group_does_not_merge_into_another_group(self):
        with self.assertRaises(MissingGroupError):
            GroupEqualOpportunity().update([(None, 1, 1), ("A", 1, 0)])
        with self.assertRaises(MissingGroupError):
            GroupEqualOpportunity().update([("", 1, 1), ("A", 1, 0)])
        with self.assertRaises(MissingGroupError):
            GroupEqualOpportunity().update([(float("nan"), 1, 1), ("A", 1, 0)])

    def test_mixed_group_types_and_invalid_binary_labels_fail(self):
        with self.assertRaises(GroupTypeError):
            GroupEqualOpportunity().update([("A", 1, 1), (1, 1, 1)])
        with self.assertRaises(MissingGroupError):
            GroupEqualOpportunity().update([(["A"], 1, 1)])
        with self.assertRaises(InvalidLabelError):
            GroupEqualOpportunity().update([("A", 2, 1)])
        with self.assertRaises(InvalidLabelError):
            GroupEqualOpportunity().update([("A", 1, None)])
        with self.assertRaises(InvalidLabelError):
            GroupEqualOpportunity().update([("A", True, 1)])
        with self.assertRaises(InvalidLabelError):
            GroupEqualOpportunity().add("A", True, 1)
        with self.assertRaises(InvalidLabelError):
            GroupEqualOpportunity().update([{"group": "A", "y_true": True, "y_pred": 1}])

    def test_duplicate_weighting_is_rejected(self):
        with self.assertRaises(InvalidLabelError):
            GroupEqualOpportunity().update([("A", 1, 1, 2)])
        with self.assertRaises(InvalidLabelError):
            GroupEqualOpportunity().add("A", 1, 1, weight=2)

    def test_merge_is_order_independent(self):
        records = [
            ("A", 0, 0), ("A", 0, 1), ("A", 1, 0), ("A", 1, 1),
            ("B", 0, 0), ("B", 0, 1), ("B", 1, 1), ("B", 1, 1),
        ]
        left = GroupEqualOpportunity().update(records[:4])
        right = GroupEqualOpportunity().update(records[4:])
        merged = GroupEqualOpportunity().merge(right).merge(left)
        direct = GroupEqualOpportunity().update(records)
        self.assertEqual(merged.result(), direct.result())

    def test_failed_merge_preserves_existing_state(self):
        target = GroupEqualOpportunity().add("A", 1, 1)
        other = GroupEqualOpportunity().add(1, 1, 1)
        with self.assertRaises(GroupTypeError):
            target.merge(other)
        self.assertEqual(target.group_count, 1)
        self.assertEqual(target.record_count, 1)

    def test_mapping_records_support_chinese_and_english_fields(self):
        report = analyze_records([
            {"群组": "A", "真实标签": 1, "预测标签": 1},
            {"group": "B", "y_true": 0, "y_pred": 1},
        ])
        self.assertEqual(report["group_count"], 2)
        self.assertEqual(report["groups"][0]["group"], "A")

    def test_failed_batch_leaves_existing_state_unchanged(self):
        calculator = GroupEqualOpportunity()
        calculator.update([("A", 1, 1)])
        with self.assertRaises(MissingGroupError):
            calculator.update([("A", 0, 0), (None, 1, 1)])
        report = calculator.result()
        self.assertEqual(report["record_count"], 1)
        self.assertEqual(report["groups"][0]["counts"]["true_positive"], 1)

        calculator = GroupEqualOpportunity()
        calculator.add("A", 1, 1)
        with self.assertRaises(InvalidLabelError):
            calculator.update([
                {"group": "A", "y_true": 0, "y_pred": 0},
                {"group": "B", "y_true": 2, "y_pred": 0},
            ])
        self.assertEqual(calculator.record_count, 1)
        self.assertEqual(calculator.group_count, 1)

    def test_sequence_rows_and_numeric_binary_labels_are_accepted(self):
        report = analyze_records([
            ["A", 0, 1],
            ("A", 1.0, 0.0),
        ])
        self.assertEqual(report["record_count"], 2)
        self.assertEqual(report["groups"][0]["support"], 2)

    def test_report_is_json_safe_with_empty_denominators(self):
        import json

        report = analyze_records([("A", 1, 1), ("B", 0, 0)])
        encoded = json.dumps(report, allow_nan=False)
        decoded = json.loads(encoded)
        self.assertIsNone(decoded["max_gap"])

if __name__ == "__main__":
    unittest.main()
