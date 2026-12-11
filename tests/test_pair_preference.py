from __future__ import annotations

import json
import math
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from pair_preference import (
    EvaluatorConfig,
    evaluate_records,
    evaluate_shards,
    exact_batch_reference,
    analyze_records,
)

ROOT = Path(__file__).resolve().parents[1]


def canonical_projection(report_dict: dict) -> dict:
    """Compare identity and statistics while ignoring slot-diagnostic orientation."""
    pairs = []
    for pair in report_dict["pairs"]:
        projected = {
            key: value
            for key, value in pair.items()
            if key not in {"presentation_orientations", "position_bias"}
        }
        pairs.append(projected)
    return {
        "status": report_dict["status"],
        "flags": report_dict["flags"],
        "diagnostics": {
            key: value
            for key, value in report_dict["diagnostics"].items()
            if key
            in {
                "records_seen",
                "valid_ballots",
                "tie_ballots",
                "decisive_ballots",
                "duplicate_votes",
                "missing_one_side",
                "missing_both_sides",
                "same_model",
                "missing_outcome",
                "invalid_outcome",
                "unparseable",
                "invalid_records",
            }
        },
        "pairs": pairs,
        "ranking": report_dict["ranking"],
    }


def make_random_records(seed: int, case: int) -> list[dict]:
    rng = random.Random(seed + case * 1009)
    model_count = rng.randint(2, 8)
    models = [f"m{index}" for index in range(model_count)]
    count = rng.randint(0, 260)
    records: list[dict] = []

    for index in range(count):
        left_model, right_model = rng.sample(models, 2)
        left_is_first = rng.choice([True, False])
        if left_is_first:
            left, right = left_model, right_model
        else:
            left, right = right_model, left_model

        roll = rng.random()
        if roll < 0.14:
            outcome: object = "tie"
        elif roll < 0.34:
            outcome = rng.choice(["left", "right"])
        elif roll < 0.40:
            outcome = rng.choice(["tie", "draw", "TIE"])
        else:
            outcome = rng.choice([left_model, right_model])

        record = {
            "vote_id": f"vote-{case}-{index}",
            "left_model": left,
            "right_model": right,
            "outcome": outcome,
            "shard_id": index % 7,
        }

        issue_roll = rng.random()
        if issue_roll < 0.05:
            record["right_model"] = None
        elif issue_roll < 0.09:
            record["left_model"] = ""
        elif issue_roll < 0.11:
            record["outcome"] = "not-a-valid-result"

        records.append(record)

    # Exact replay duplicates, including duplicates of malformed records.
    for _ in range(rng.randint(0, 25)):
        source = rng.choice(records) if records else None
        if source is not None:
            records.append(dict(source))

    rng.shuffle(records)
    return records


class SpecialStateTests(unittest.TestCase):
    def test_empty_batch_is_distinct_and_json_finite(self) -> None:
        report = evaluate_records([])
        self.assertEqual(report.status, "empty")
        self.assertEqual(report.flags, ["empty_input"])
        self.assertEqual(report.pairs, [])
        self.assertEqual(report.ranking, [])
        encoded = json.loads(report.to_json())
        self.assertEqual(encoded["status"], "empty")

    def test_tie_only_has_distinct_pair_state_and_finite_interval(self) -> None:
        records = [
            {"vote_id": "t1", "left_model": "a", "right_model": "b", "outcome": "tie"},
            {"vote_id": "t2", "left_model": "b", "right_model": "a", "outcome": "tie"},
        ]
        report = evaluate_records(records)
        self.assertEqual(report.status, "all_ties")
        self.assertIn("tie_samples_present", report.flags)
        self.assertEqual(len(report.pairs), 1)
        pair = report.pairs[0]
        self.assertEqual(pair["status"], "tie_only")
        self.assertEqual((pair["low_wins"], pair["high_wins"], pair["ties"]), (0, 0, 2))
        self.assertEqual(pair["low_win_rate"], 0.0)
        self.assertIsNotNone(pair["low_win_rate_ci"]["upper"])
        self.assertTrue(math.isfinite(pair["low_win_rate_ci"]["upper"]))
        self.assertIsNone(pair["low_decisive_win_rate"])
        self.assertEqual([entry["model_id"] for entry in report.ranking], ["a", "b"])

    def test_duplicate_vote_is_counted_once(self) -> None:
        records = [
            {"vote_id": "d1", "left_model": "a", "right_model": "b", "outcome": "left"},
            {"vote_id": "d1", "left_model": "a", "right_model": "b", "outcome": "left"},
            {"vote_id": "d2", "left_model": "a", "right_model": "b", "outcome": "tie"},
        ]
        result = analyze_records(records)
        self.assertEqual(result.diagnostics.duplicate_votes, 1)
        self.assertEqual(result.diagnostics.valid_ballots, 2)
        pair = result.report.pairs[0]
        self.assertEqual((pair["low_wins"], pair["high_wins"], pair["ties"]), (1, 0, 1))
        self.assertEqual(result.report.status, "ok")
        self.assertIn("duplicate_votes_detected", result.report.flags)

    def test_all_one_side_missing_is_not_tie(self) -> None:
        records = [
            {"vote_id": "m1", "left_model": "a", "right_model": None, "outcome": "left"},
            {"vote_id": "m2", "left_model": "a", "right_model": "", "outcome": None},
        ]
        report = evaluate_records(records)
        self.assertEqual(report.status, "all_missing_one_side")
        self.assertEqual(report.diagnostics["missing_one_side"], 2)
        self.assertEqual(report.diagnostics["valid_ballots"], 0)
        self.assertEqual(report.diagnostics["tie_ballots"], 0)
        self.assertEqual(report.pairs, [])
        self.assertEqual(report.ranking, [])
        text = report.to_json()
        self.assertNotIn("NaN", text)
        self.assertNotIn("Infinity", text)

    def test_mixed_missing_side_keeps_valid_pair(self) -> None:
        records = [
            {"vote_id": "ok", "left_model": "a", "right_model": "b", "outcome": "a"},
            {"vote_id": "missing", "left_model": "a", "right_model": None, "outcome": "a"},
        ]
        report = evaluate_records(records)
        self.assertEqual(report.status, "ok")
        self.assertEqual(report.diagnostics["missing_one_side"], 1)
        self.assertEqual(report.diagnostics["valid_ballots"], 1)
        self.assertEqual(report.pairs[0]["low_wins"], 1)


class OrderAndShardTests(unittest.TestCase):
    def test_swapping_presentation_with_model_identity_preserves_metrics(self) -> None:
        records = [
            {"vote_id": "v1", "left_model": "m1", "right_model": "m2", "outcome": "m1"},
            {"vote_id": "v2", "left_model": "m2", "right_model": "m1", "outcome": "m1"},
            {"vote_id": "v3", "left_model": "m1", "right_model": "m3", "outcome": "tie"},
            {"vote_id": "v4", "left_model": "m3", "right_model": "m1", "outcome": "m3"},
            {"vote_id": "v5", "left_model": "m2", "right_model": "m3", "outcome": "right"},
            {"vote_id": "v6", "left_model": "m3", "right_model": "m2", "outcome": "left"},
        ]
        swapped = []
        for record in records:
            item = dict(record)
            item["left_model"], item["right_model"] = record["right_model"], record["left_model"]
            if item["outcome"] == "left":
                item["outcome"] = "right"
            elif item["outcome"] == "right":
                item["outcome"] = "left"
            swapped.append(item)

        first = canonical_projection(evaluate_records(records).to_dict())
        second = canonical_projection(evaluate_records(swapped).to_dict())
        self.assertEqual(second, first)

    def test_shuffled_shards_match_whole_batch_and_reruns(self) -> None:
        records = make_random_records(20261211, 7)
        whole = evaluate_records(records)

        shards = [records[index::5] for index in range(5)]
        rng = random.Random(99)
        rng.shuffle(shards)
        for shard in shards:
            rng.shuffle(shard)
        sharded = evaluate_shards(shards)

        whole_projection = canonical_projection(whole.to_dict())
        shard_projection = canonical_projection(sharded.to_dict())
        self.assertEqual(shard_projection["pairs"], whole_projection["pairs"])
        self.assertEqual(shard_projection["ranking"], whole_projection["ranking"])
        for key in ("valid_ballots", "duplicate_votes", "missing_one_side", "records_seen"):
            self.assertEqual(shard_projection["diagnostics"][key], whole_projection["diagnostics"][key])

        reordered = list(records)
        random.Random(123).shuffle(reordered)
        rerun = evaluate_records(reordered)
        self.assertEqual(rerun.to_json(), whole.to_json())

    def test_state_grows_with_active_pairs_not_replays(self) -> None:
        records: list[dict] = []
        model_count = 1000
        for index in range(100_000):
            left = index % model_count
            right = (index * 7 + 13) % model_count
            if right == left:
                right = (right + 1) % model_count
            outcome = "tie" if index % 17 == 0 else f"m{left}"
            records.append(
                {
                    "vote_id": f"state-vote-{index}",
                    "left_model": f"m{left}",
                    "right_model": f"m{right}",
                    "outcome": outcome,
                }
            )
        batch = analyze_records(records * 6)
        expected_pairs = {
            tuple(sorted((f"m{left}", f"m{right}")))
            for left, right in (
                (index % model_count, (index * 7 + 13) % model_count)
                for index in range(100_000)
            )
        }
        # The cycle can collapse a few directed edges into the same unordered
        # pair; the invariant is that state equals the distinct canonical set.
        self.assertEqual(batch.accumulator.active_pair_count, len(expected_pairs))
        self.assertEqual(batch.diagnostics.records_seen, 600_000)
        self.assertEqual(batch.diagnostics.valid_ballots, 100_000)
        self.assertEqual(batch.diagnostics.duplicate_votes, 500_000)
        self.assertEqual(batch.report.diagnostics["active_model_pairs"], len(expected_pairs))


class ReferenceParityTests(unittest.TestCase):
    def test_compact_tuple_path_matches_mapping_path(self) -> None:
        mapping_records = [
            {"vote_id": "t1", "left_model": "a", "right_model": "b", "outcome": "a"},
            {"vote_id": "t2", "left_model": "b", "right_model": "a", "outcome": "tie"},
            {"vote_id": "t1", "left_model": "a", "right_model": "b", "outcome": "a"},
        ]
        tuple_records = [
            ("t1", "a", "b", "a"),
            ("t2", "b", "a", "tie"),
            ("t1", "a", "b", "a"),
        ]
        mapping_report = evaluate_records(mapping_records).to_dict()
        tuple_report = evaluate_records(tuple_records).to_dict()
        self.assertEqual(tuple_report, mapping_report)
        reference = exact_batch_reference(tuple_records)
        self.assertEqual(reference["diagnostics"]["duplicate_votes"], 1)
        self.assertEqual(reference["pairs"][0]["low_wins"], 1)
        self.assertEqual(reference["pairs"][0]["ties"], 1)

    def test_random_batches_match_decimal_reference(self) -> None:
        config = EvaluatorConfig(confidence=0.95)
        for case in range(90):
            records = make_random_records(20261211, case)
            actual = evaluate_records(records, config)
            reference = exact_batch_reference(records, config)
            actual_dict = actual.to_dict()

            for key in (
                "records_seen",
                "valid_ballots",
                "tie_ballots",
                "decisive_ballots",
                "duplicate_votes",
                "missing_one_side",
                "missing_both_sides",
                "same_model",
                "missing_outcome",
                "invalid_outcome",
                "unparseable",
            ):
                self.assertEqual(
                    actual_dict["diagnostics"][key],
                    reference["diagnostics"][key],
                    msg=f"diagnostic {key} mismatch in case {case}",
                )

            actual_pairs = {(p["model_low"], p["model_high"]): p for p in actual_dict["pairs"]}
            self.assertEqual(len(actual_pairs), len(reference["pairs"]))
            for expected in reference["pairs"]:
                key = (expected["model_low"], expected["model_high"])
                actual_pair = actual_pairs[key]
                for field in (
                    "low_wins",
                    "high_wins",
                    "ties",
                    "total",
                    "decisive_total",
                ):
                    self.assertEqual(
                        actual_pair[field],
                        expected[field],
                        msg=f"count {field} mismatch case {case} pair {key}",
                    )
                for field in (
                    "low_win_rate",
                    "high_win_rate",
                    "tie_rate",
                    "low_decisive_win_rate",
                    "high_decisive_win_rate",
                    "low_tie_adjusted_win_rate",
                    "high_tie_adjusted_win_rate",
                ):
                    actual_value = actual_pair[field]
                    expected_value = expected[field]
                    self.assertCloseRate(actual_value, expected_value, case, field, key)

                for direction in ("low", "high"):
                    for interval_field in ("win_rate_ci", "decisive_win_rate_ci"):
                        actual_ci = actual_pair[f"{direction}_{interval_field}"]
                        expected_ci = expected[f"{direction}_{interval_field}"]
                        self.assertAlmostEqual(actual_ci["lower"], expected_ci["lower"], delta=1e-12)
                        self.assertAlmostEqual(actual_ci["upper"], expected_ci["upper"], delta=1e-12)

            self.assertEqual(
                [entry["model_id"] for entry in actual_dict["ranking"]],
                [entry["model_id"] for entry in reference["ranking"]],
                msg=f"ranking mismatch case {case}",
            )

    def assertCloseRate(self, actual: float | None, expected: float | None, case: int, field: str, key: tuple) -> None:
        if expected is None:
            self.assertIsNone(actual, msg=f"{field} case {case} {key}")
            return
        self.assertIsNotNone(actual, msg=f"{field} case {case} {key}")
        self.assertAlmostEqual(actual, expected, delta=1e-12, msg=f"{field} case {case} {key}")


class CliTests(unittest.TestCase):
    def test_jsonl_cli_writes_report(self) -> None:
        records = [
            {"vote_id": "c1", "left_model": "a", "right_model": "b", "outcome": "a"},
            {"vote_id": "c2", "left_model": "b", "right_model": "a", "outcome": "tie"},
        ]
        with tempfile.TemporaryDirectory() as directory:
            input_path = Path(directory) / "records.jsonl"
            output_path = Path(directory) / "report.json"
            input_path.write_text("\n".join(json.dumps(item) for item in records) + "\n", encoding="utf-8")
            result = subprocess.run(
                [sys.executable, "-m", "pair_preference", "evaluate", str(input_path), "--output", str(output_path)],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=False,
                timeout=30,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertEqual(report["status"], "ok")
            self.assertEqual(report["pairs"][0]["ties"], 1)

if __name__ == "__main__":
    unittest.main()
