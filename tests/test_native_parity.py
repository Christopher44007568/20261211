import random
import unittest
from pathlib import Path

from ranking_metrics import RankingConfig, evaluate_records
from ranking_metrics.native import LIBRARY_PATH, NativeRankingAggregator, load_native_library


@unittest.skipUnless(LIBRARY_PATH.exists(), "build the C++17 kernel with ./build.sh first")
class NativeParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.library = load_native_library()

    def test_trap_cases_match_python_reference(self):
        records = [
            {"user_id": "u1", "candidate_id": "a", "score": 0.9, "relevance": 1},
            {"user_id": "u1", "candidate_id": "b", "score": 0.8, "relevance": 0},
            {"user_id": "u1", "candidate_id": "c", "score": 0.7, "relevance": 1},
            {"user_id": "u1", "candidate_id": "a", "score": 0.9, "relevance": 1},
            {"user_id": "tie", "candidate_id": "z", "score": 1.0, "relevance": 1},
            {"user_id": "tie", "candidate_id": "y", "score": 1.0, "relevance": 0},
            {"user_id": "tie", "candidate_id": "x", "score": 1.0, "relevance": 1},
            {"user_id": "missing", "candidate_id": "m", "score": 0.4, "relevance": None},
            {"user_id": "missing", "candidate_id": "r", "score": 0.3, "relevance": 1},
        ]
        python_report = evaluate_records(records, empty_users=["empty"])
        native = NativeRankingAggregator(library=self.library)
        try:
            native.add_many(records)
            native.declare_user("empty")
            native_report = native.finalize()
        finally:
            native.close()

        self.assertEqual(native_report["backend"], "cpp17-ctypes")
        self.assertEqual(native_report["user_count"], python_report.user_count)
        self.assertEqual(native_report["unique_candidates"], python_report.unique_candidates)
        self.assertEqual(native_report["duplicate_observations"], python_report.duplicate_observations)
        self.assertAlmostEqual(native_report["mean_ndcg"], python_report.mean_ndcg, places=14)
        self.assertAlmostEqual(native_report["mean_hit_rate"], python_report.mean_hit_rate, places=14)

        for user_id, metric in python_report.user_metrics.items():
            native_metric = native_report["user_metrics"][str(user_id)]
            self.assertAlmostEqual(
                native_metric["ndcg"] or 0.0,
                metric.ndcg or 0.0,
                places=12,
                msg=f"NDCG mismatch for {user_id}",
            )
            self.assertEqual(
                native_metric["hit_rate"],
                metric.hit_rate,
                msg=f"HitRate mismatch for {user_id}",
            )
            self.assertEqual(native_metric["unique_candidate_count"], metric.unique_candidate_count)
            self.assertEqual(native_metric["duplicate_observations"], metric.duplicate_observations)

    def test_random_shards_match_python_across_configs(self):
        rng = random.Random(50069)
        for case in range(20):
            records = []
            for user_id in range(rng.randint(1, 8)):
                for candidate_index in range(rng.randint(1, 25)):
                    score = round(rng.random() * 10.0) / 2.0
                    roll = rng.random()
                    relevance = None if roll < 0.3 else rng.choice([0, 1, 2])
                    records.append((user_id, candidate_index, score, relevance))
            for _ in range(rng.randint(0, 5)):
                if records:
                    records.append(rng.choice(records))
            rng.shuffle(records)

            config = RankingConfig(
                k=None if case % 2 else rng.choice([1, 3, 8]),
                gain_policy=rng.choice(["exponential", "linear"]),
            )
            python_report = evaluate_records(records, config=config)
            native = NativeRankingAggregator(config=config, library=self.library)
            try:
                native.add_many(records)
                native_report = native.finalize()
            finally:
                native.close()

            self.assertAlmostEqual(
                native_report["mean_ndcg"],
                python_report.mean_ndcg,
                places=11,
                msg=f"case {case} NDCG",
            )
            self.assertAlmostEqual(
                native_report["mean_hit_rate"],
                python_report.mean_hit_rate,
                places=12,
                msg=f"case {case} HitRate",
            )


if __name__ == "__main__":
    unittest.main()
