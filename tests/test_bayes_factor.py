from __future__ import annotations

import json
import math
import tempfile
import unittest
import contextlib
import io
from pathlib import Path

from bayes_factor import (
    BayesFactorTracker,
    InvalidPriorError,
    ShardSummary,
    merge_shards,
)
from bayes_factor.mathcore import beta_quantile
from bayes_factor.prior import PriorSpec


class PriorTests(unittest.TestCase):
    def test_decimal_scale_is_preserved(self) -> None:
        prior = PriorSpec.create("1e-300")
        self.assertEqual(str(prior.scale), "1E-300")
        self.assertEqual(prior.alpha, prior.beta)
        self.assertEqual(str(prior.alpha), "5E-301")

    def test_explicit_beta_parameters(self) -> None:
        prior = PriorSpec.create(prior_alpha="0.5", prior_beta="0.5")
        self.assertEqual(prior.scale, 1)

    def test_invalid_scale(self) -> None:
        for value in ("0", "-1", "nan", "inf", ""):
            with self.assertRaises(InvalidPriorError):
                PriorSpec.create(value)


class FormulaTests(unittest.TestCase):
    def test_empty_data_is_tie_for_every_scale(self) -> None:
        for scale in ("1e-300", "0.1", "1", "1e12", "1e300"):
            tracker = BayesFactorTracker(prior_scale=scale)
            report = tracker.result()
            self.assertEqual(report.direction, "tie", scale)
            self.assertEqual(report.log_evidence_difference_decimal, 0)
            self.assertEqual(report.effective_sample_sizes["common"], PriorSpec.create(scale).scale)

    def test_known_beta_quantiles(self) -> None:
        self.assertAlmostEqual(beta_quantile(0.5, 0.5, 0.025), 0.001541333133436, delta=1e-12)
        self.assertAlmostEqual(beta_quantile(10, 1, 0.025), 0.025 ** 0.1, places=12)
        self.assertAlmostEqual(beta_quantile(1, 10, 0.975), 1 - 0.025 ** 0.1, places=12)
        self.assertAlmostEqual(beta_quantile(1000, 1000, 0.025), 0.4780947196206847, delta=1e-10)

    def test_extreme_tiny_scale_is_finite_and_direction_stable(self) -> None:
        tracker = BayesFactorTracker(prior_scale="1e-300")
        tracker.state.a_success = 0
        tracker.state.a_failure = 100
        tracker.state.b_success = 0
        tracker.state.b_failure = 100
        report = tracker.result()
        self.assertTrue(math.isfinite(report.log_evidence_difference))
        self.assertLess(report.log_evidence_difference_decimal, 0)
        self.assertEqual(report.direction, "favor_common_rate")
        self.assertAlmostEqual(float(report.log_evidence_difference_decimal), -math.log(2), delta=1e-12)

    def test_large_integer_counts_are_not_truncated(self) -> None:
        huge = 10**100
        tracker = BayesFactorTracker(prior_scale="1")
        tracker.state.a_success = huge
        tracker.state.a_failure = 0
        tracker.state.b_success = 0
        tracker.state.b_failure = huge
        report = tracker.result()
        self.assertEqual(report.counts.a_success, huge)
        self.assertEqual(report.counts.b_failure, huge)
        self.assertGreater(report.log_evidence_difference_decimal, 0)
        self.assertTrue(report.direction == "favor_separate_rates")


class StreamingAndShardTests(unittest.TestCase):
    def test_record_shapes_and_missing(self) -> None:
        tracker = BayesFactorTracker(prior_scale="1")
        applied = tracker.update_many([
            ("A", 1),
            ("a", "failure"),
            {"group": "control", "converted": False},
            {"arm": "treatment", "outcome": "yes"},
            {"group_id": "B", "success": 1},
            None,
            {"missing": True},
            {"observed": False},
        ])
        self.assertEqual(applied, 5)
        self.assertEqual(tracker.state.missing, 3)
        self.assertEqual(
            (tracker.state.a_success, tracker.state.a_failure),
            (1, 2),
        )
        self.assertEqual(
            (tracker.state.b_success, tracker.state.b_failure),
            (2, 0),
        )

    def test_shard_merge_permutation_and_empty_shard(self) -> None:
        records = [
            ("A", 1), ("A", 0), ("B", 1), None,
            {"group": "A", "outcome": 1}, {"missing": True},
            ("B", 0), ("B", 1),
        ]
        one_pass = BayesFactorTracker(prior_scale="0.7")
        one_pass.update_many(records)
        expected = one_pass.result().to_dict()

        chunks = [records[:2], records[2:4], records[4:6], records[6:]]
        summaries = []
        for index, chunk in enumerate(chunks):
            shard = BayesFactorTracker(prior_scale="0.7")
            shard.update_many(chunk)
            summaries.append(shard.summary(f"shard-{index}"))
        summaries.append(ShardSummary(0, 0, 0, 0, shard_id="empty"))

        merged = merge_shards(list(reversed(summaries)), prior_scale="0.7")
        actual = merged.result().to_dict()
        self.assertEqual(actual["counts"], expected["counts"])
        self.assertEqual(actual["log_evidence_difference_decimal"], expected["log_evidence_difference_decimal"])
        self.assertEqual(actual["direction"], expected["direction"])

        reordered = merge_shards(summaries, prior_scale="0.7")
        self.assertEqual(
            reordered.result().to_dict()["log_evidence_difference_decimal"],
            expected["log_evidence_difference_decimal"],
        )

    def test_report_is_json_serializable_without_nonfinite(self) -> None:
        tracker = BayesFactorTracker(prior_scale="1e-300")
        tracker.update_many([("A", 1)] * 10 + [("B", 0)] * 12)
        payload = tracker.result().to_dict()
        text = json.dumps(payload, ensure_ascii=False, allow_nan=False)
        self.assertIn("log_evidence_difference_decimal", text)

    def test_cli_calc(self) -> None:
        from bayes_factor.cli import main

        with tempfile.TemporaryDirectory() as directory:
            input_path = Path(directory) / "records.jsonl"
            output_path = Path(directory) / "report.json"
            input_path.write_text(
                "\n".join([
                    json.dumps({"group": "A", "outcome": 1}),
                    json.dumps({"group": "A", "outcome": 0}),
                    json.dumps({"group": "B", "outcome": 1}),
                    "null",
                ]) + "\n",
                encoding="utf-8",
            )
            with contextlib.redirect_stdout(io.StringIO()):
                code = main([
                    "calc", "--input", str(input_path),
                    "--output", str(output_path), "--prior-scale", "1",
                ])
            self.assertEqual(code, 0)
            report = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertEqual(report["counts"]["group_a_success"], 1)
            self.assertEqual(report["counts"]["group_a_failure"], 1)
            self.assertEqual(report["counts"]["group_b_success"], 1)
            self.assertEqual(report["missing_updates"], 1)


if __name__ == "__main__":
    unittest.main()
