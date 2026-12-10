import csv
import io
import json
import math
import random
import tempfile
import unittest
from pathlib import Path

from ranking_metrics import (
    RankingAggregator,
    RankingConfig,
    RankingMetricError,
    RankingRecord,
    evaluate_records,
)
from ranking_metrics.cli import main as cli_main
from ranking_metrics.reference import exact_evaluate_users


def expected_ndcg(gains):
    dcg = sum(gain / math.log2(position + 1) for position, gain in enumerate(gains, start=1))
    ideal = sorted(gains, reverse=True)
    idcg = sum(gain / math.log2(position + 1) for position, gain in enumerate(ideal, start=1))
    return dcg / idcg if idcg else 0.0


class ExactSemanticsTests(unittest.TestCase):
    def test_known_binary_ranking_and_deterministic_tie_identity(self):
        records = [
            ("u1", "a", 0.9, 1),
            ("u1", "b", 0.8, 0),
            ("u1", "c", 0.7, 1),
            # Equal scores are ordered by candidate identity, not relevance.
            ("tie", "z", 1.0, 1),
            ("tie", "y", 1.0, 0),
            ("tie", "x", 1.0, 1),
        ]
        report = evaluate_records(records, include_ranking=True)
        u1 = report.user_metrics["u1"]

        self.assertEqual([item.candidate_id for item in u1.ranked_candidates], ["a", "b", "c"])
        self.assertAlmostEqual(u1.dcg, 1.5, places=15)
        self.assertAlmostEqual(u1.idcg, 1.0 + 1.0 / math.log2(3), places=15)
        self.assertAlmostEqual(u1.ndcg, expected_ndcg([1.0, 0.0, 1.0]), places=15)
        self.assertEqual(u1.hit_rate, 1.0)

        tie = report.user_metrics["tie"]
        self.assertEqual(
            [(item.candidate_id, item.gain) for item in tie.ranked_candidates],
            [("x", 1.0), ("y", 0.0), ("z", 1.0)],
        )
        self.assertAlmostEqual(tie.ndcg, u1.ndcg, places=15)
        self.assertEqual(tie.hit_rate, 1.0)

    def test_missing_relevance_is_zero_but_identity_remains_in_ranking(self):
        report = evaluate_records(
            [
                ("u", "high-score-unlabeled", 2.0, None),
                ("u", "lower-score-relevant", 1.0, 1),
            ],
            include_ranking=True,
        )
        metric = report.user_metrics["u"]
        self.assertEqual(
            [item.candidate_id for item in metric.ranked_candidates],
            ["high-score-unlabeled", "lower-score-relevant"],
        )
        self.assertIsNone(metric.ranked_candidates[0].relevance)
        self.assertEqual(metric.ranked_candidates[0].gain, 0.0)
        self.assertAlmostEqual(metric.dcg, 1.0 / math.log2(3), places=15)
        self.assertAlmostEqual(metric.idcg, 1.0, places=15)
        self.assertAlmostEqual(metric.ndcg, 1.0 / math.log2(3), places=15)
        self.assertEqual(metric.hit_rate, 1.0)

    def test_empty_user_has_explicit_policy_and_count(self):
        default_report = evaluate_records([], empty_users=["empty"])
        self.assertEqual(default_report.user_count, 1)
        self.assertEqual(default_report.empty_user_count, 1)
        self.assertEqual(default_report.effective_user_count, 1)
        self.assertEqual(default_report.mean_ndcg, 0.0)
        self.assertEqual(default_report.mean_hit_rate, 0.0)
        self.assertEqual(default_report.user_metrics["empty"].ndcg, 0.0)

        excluded = evaluate_records(
            [],
            config=RankingConfig(empty_user_policy="exclude"),
            empty_users=["empty"],
        )
        metric = excluded.user_metrics["empty"]
        self.assertFalse(metric.effective)
        self.assertIsNone(metric.ndcg)
        self.assertIsNone(metric.hit_rate)
        self.assertEqual(metric.exclusion_reason, "empty_user")
        self.assertEqual(excluded.effective_user_count, 0)
        self.assertIsNone(excluded.mean_ndcg)
        self.assertIsNone(excluded.mean_hit_rate)

        aggregator = RankingAggregator()
        aggregator.declare_user("agg-empty")
        report = aggregator.finalize()
        self.assertIn("agg-empty", report.user_metrics)
        self.assertEqual(report.empty_user_count, 1)

    def test_duplicate_candidate_and_repeated_submission_have_one_gain(self):
        unique_rows = [
            {"user_id": "u", "candidate_id": "relevant", "score": 0.9, "relevance": 1},
            {"user_id": "u", "candidate_id": "irrelevant", "score": 0.8, "relevance": 0},
        ]
        repeated_shard = unique_rows * 3
        aggregator = RankingAggregator()
        aggregator.add_many(repeated_shard)
        aggregator.add_many(list(unique_rows))  # Entire submission replayed.
        report = aggregator.finalize(include_ranking=True)
        metric = report.user_metrics["u"]

        self.assertEqual(metric.unique_candidate_count, 2)
        self.assertEqual(report.unique_candidates, 2)
        self.assertEqual(report.total_observations, 8)
        self.assertEqual(report.duplicate_observations, 6)
        self.assertEqual(len(metric.ranked_candidates), 2)
        self.assertAlmostEqual(metric.ndcg, evaluate_records(unique_rows).user_metrics["u"].ndcg)
        self.assertEqual(metric.hit_rate, 1.0)

        first = RankingAggregator().add_many(unique_rows[:1])
        second = RankingAggregator().add_many(unique_rows[1:])
        first.merge(second)
        merged = first.finalize()
        self.assertEqual(merged.unique_candidates, 2)
        self.assertAlmostEqual(
            merged.mean_ndcg,
            evaluate_records(unique_rows).mean_ndcg,
            places=15,
        )

    def test_tail_relevant_item_is_not_truncated_in_full_list(self):
        records = []
        for index in range(49):
            records.append(("u", f"zero-{index:02d}", 1.0 - index * 0.001, 0))
        records.append(("u", "tail-relevant", 0.0, 2))
        report = evaluate_records(records, include_ranking=True)
        metric = report.user_metrics["u"]

        self.assertEqual(len(metric.ranked_candidates), 50)
        self.assertEqual(metric.ranked_candidates[-1].candidate_id, "tail-relevant")
        self.assertGreater(metric.ndcg, 0.15)
        self.assertEqual(metric.hit_rate, 1.0)
        expected_tail_gain = 2.0**2 - 1.0
        expected_dcg = expected_tail_gain / math.log2(51)
        self.assertAlmostEqual(metric.dcg, expected_dcg, places=12)

        cutoff_report = evaluate_records(records, config=RankingConfig(k=10))
        cutoff_metric = cutoff_report.user_metrics["u"]
        self.assertEqual(cutoff_metric.ndcg, 0.0)
        self.assertEqual(cutoff_metric.hit_rate, 0.0)

    def test_explicit_k_uses_standard_ideal_cutoff(self):
        records = [
            ("u", "a", 0.9, 1),
            ("u", "b", 0.8, 0),
            ("u", "c", 0.7, 1),
        ]
        full = evaluate_records(records, config=RankingConfig(k=3))
        self.assertAlmostEqual(
            full.user_metrics["u"].ndcg,
            expected_ndcg([1.0, 0.0, 1.0]),
            places=15,
        )
        at_one = evaluate_records(records, config=RankingConfig(k=1)).user_metrics["u"]
        # Top actual item is relevant, and IDCG@1 is also one.
        self.assertEqual(at_one.ndcg, 1.0)
        self.assertEqual(at_one.hit_rate, 1.0)

    def test_input_shapes_and_record_object(self):
        tuple_report = evaluate_records([("u", "c", 1.0, 1)])
        dict_report = evaluate_records(
            [{"uid": "u", "item_id": "c", "model_score": 1.0, "grade": 1}]
        )
        object_report = evaluate_records([RankingRecord("u", "c", 1.0, 1)])
        for report in (tuple_report, dict_report, object_report):
            self.assertAlmostEqual(report.mean_ndcg, 1.0, places=15)
            self.assertEqual(report.mean_hit_rate, 1.0)

    def test_invalid_configuration_and_non_finite_score(self):
        with self.assertRaises(RankingMetricError):
            RankingConfig(k=0)
        with self.assertRaises(RankingMetricError):
            RankingConfig(gain_policy="unknown")
        with self.assertRaises(RankingMetricError):
            evaluate_records([("u", "c", float("nan"), 1)])

    def test_reset_clears_previous_state(self):
        aggregator = RankingAggregator()
        aggregator.add_many([("old", "c", 1.0, 1)])
        old_report = aggregator.finalize()
        self.assertIn("old", old_report.user_metrics)
        aggregator.reset()
        aggregator.add_many([("new", "c", 1.0, 0)])
        report = aggregator.finalize()
        self.assertEqual(list(report.user_metrics), ["new"])
        self.assertEqual(report.unique_candidates, 1)


class RandomizedShardParityTests(unittest.TestCase):
    def test_random_shards_user_order_and_reference_match(self):
        rng = random.Random(50069)
        for case in range(80):
            user_count = rng.randint(1, 12)
            users: dict[int, list[tuple[int, float, float | None]]] = {}
            flat_records = []

            for user_id in range(user_count):
                candidate_count = rng.randint(0, 35)
                rows = []
                for candidate_index in range(candidate_count):
                    score = round(rng.random() * 20.0) / 4.0
                    roll = rng.random()
                    if roll < 0.35:
                        relevance = rng.choice([0, 1, 2, 3])
                    elif roll < 0.5:
                        relevance = None
                    else:
                        relevance = 0
                    candidate_id = candidate_index if case % 2 == 0 else f"item-{candidate_index:03d}"
                    row = (user_id, candidate_id, score, relevance)
                    rows.append((candidate_id, score, relevance))
                    flat_records.append(row)

                # Exact repeated submissions and duplicate candidate rows.
                for _ in range(rng.randint(0, 4)):
                    if rows:
                        row = rng.choice(rows)
                        duplicate = (user_id, row[0], row[1], row[2])
                        flat_records.append(duplicate)
                users[user_id] = rows

            rng.shuffle(flat_records)
            shard_count = rng.randint(1, 7)
            shards = [flat_records[i::shard_count] for i in range(shard_count)]
            rng.shuffle(shards)

            config = RankingConfig(
                k=None if case % 3 else rng.choice([1, 2, 5, 10]),
                gain_policy=rng.choice(["exponential", "linear"]),
                empty_user_policy=rng.choice(["include_zero", "exclude"]),
            )
            aggregator = RankingAggregator(config)
            for shard in shards:
                aggregator.add_many(shard)
            for user_id in users:
                aggregator.declare_user(user_id)
            aggregator.declare_user(999)
            report = aggregator.finalize()

            grouped_reference = {
                user_id: rows for user_id, rows in users.items()
            }
            grouped_reference[999] = []
            reference = exact_evaluate_users(
                grouped_reference,
                k=config.k,
                gain_policy=config.gain_policy,
                include_empty_users=config.empty_user_policy == "include_zero",
            )

            self.assertEqual(report.user_count, len(reference["user_metrics"]))
            self.assertEqual(report.effective_user_count, reference["effective_user_count"])
            self.assertEqual(report.unique_candidates, reference["unique_candidates"])
            self.assertAlmostEqual(report.mean_ndcg, reference["mean_ndcg"], places=12)
            self.assertAlmostEqual(report.mean_hit_rate, reference["mean_hit_rate"], places=12)

            for user_id, reference_metric in reference["user_metrics"].items():
                actual = report.user_metrics[user_id]
                self.assertAlmostEqual(actual.ndcg or 0.0, reference_metric["ndcg"] or 0.0, places=12)
                self.assertAlmostEqual(actual.hit_rate or 0.0, reference_metric["hit_rate"] or 0.0, places=12)
                self.assertEqual(actual.unique_candidate_count, reference_metric["unique_candidate_count"])

            # Replaying the same shard set into a fresh aggregator must produce
            # the same result even if shard order is reversed.
            reversed_aggregator = RankingAggregator(config)
            for shard in reversed(shards):
                reversed_aggregator.add_many(shard)
            for user_id in users:
                reversed_aggregator.declare_user(user_id)
            reversed_aggregator.declare_user(999)
            reversed_report = reversed_aggregator.finalize()
            self.assertEqual(
                report.to_dict(),
                reversed_report.to_dict(),
            )


class CliAndIoTests(unittest.TestCase):
    def test_cli_jsonl_csv_and_output(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            jsonl_path = root / "shard-1.jsonl"
            csv_path = root / "shard-2.csv"
            output_path = root / "report.json"
            jsonl_path.write_text(
                "\n".join(
                    [
                        json.dumps({"user_id": "u1", "candidate_id": "a", "score": 1.0, "relevance": 1}),
                        json.dumps({"user_id": "u1", "candidate_id": "b", "score": 0.5, "relevance": 0}),
                        json.dumps({"user_id": "u2", "candidate_id": "c", "score": 0.2, "relevance": None}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            csv_path.write_text(
                "user_id,candidate_id,score,relevance\n"
                "u1,a,1.0,1\n"
                "u1,d,0.9,1\n",
                encoding="utf-8",
            )
            exit_code = cli_main(
                [
                    str(jsonl_path),
                    str(csv_path),
                    "--gain",
                    "linear",
                    "--output",
                    str(output_path),
                ]
            )
            self.assertEqual(exit_code, 0)
            report = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertEqual(report["unique_candidates"], 4)
            self.assertIn("u1", report["user_metrics"])
            self.assertIn("u2", report["user_metrics"])
            self.assertGreater(report["user_metrics"]["u1"]["ndcg"], 0.0)

    def test_grouped_json_preserves_empty_user_and_tuple_candidates(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            grouped_path = root / "grouped.json"
            output_path = root / "grouped-report.json"
            grouped_path.write_text(
                json.dumps(
                    {
                        "users": [
                            {
                                "user_id": "u1",
                                "candidates": [
                                    {"candidate_id": "a", "score": 1.0, "relevance": 1},
                                    ["b", 0.5, 0],
                                ],
                            },
                            {"user_id": "empty", "candidates": []},
                        ],
                        "mapping": {"ignored": True},
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            exit_code = cli_main(
                [
                    str(grouped_path),
                    "--output",
                    str(output_path),
                    "--include-ranking",
                ]
            )
            self.assertEqual(exit_code, 0)
            report = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertEqual(report["user_count"], 2)
            self.assertEqual(report["empty_user_count"], 1)
            self.assertEqual(report["unique_candidates"], 2)
            self.assertTrue(report["user_metrics"]["empty"]["effective"])
            self.assertEqual(report["user_metrics"]["empty"]["ndcg"], 0.0)
            self.assertEqual(
                [item["candidate_id"] for item in report["user_metrics"]["u1"]["ranked_candidates"]],
                ["a", "b"],
            )

    def test_evaluate_user_groups_api(self):
        from ranking_metrics import evaluate_user_groups

        report = evaluate_user_groups(
            {
                "u": [("a", 0.9, 1), ("b", 0.8, 0)],
                "empty": [],
            },
            include_ranking=True,
        )
        self.assertEqual(report.user_count, 2)
        self.assertEqual(report.empty_user_count, 1)
        self.assertEqual(report.unique_candidates, 2)
        self.assertEqual(
            [item.candidate_id for item in report.user_metrics["u"].ranked_candidates],
            ["a", "b"],
        )


if __name__ == "__main__":
    unittest.main()
