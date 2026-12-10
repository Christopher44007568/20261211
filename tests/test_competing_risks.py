from __future__ import annotations

import json
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from competing_risks import (
    CompetingRiskAccumulator,
    compute_cif,
    exact_reference,
)

ROOT = Path(__file__).resolve().parents[1]


class HandCalculatedCIFTests(unittest.TestCase):
    def test_known_example_matches_exact_fractions(self) -> None:
        records = [
            (1, "A"),
            (1, "A"),
            (1, 0),
            (2, "B"),
            (2, "B"),
            (2, "B"),
            (3, 0),
            (3, 0),
            (4, "A"),
            (4, 0),
        ]
        report = compute_cif(records)

        self.assertEqual(report.n_subjects, 10)
        self.assertEqual(report.event_count, 6)
        self.assertEqual(report.censor_count, 4)
        self.assertEqual(report.times, [1, 2, 4])
        self.assertEqual(report.all_times, [1, 2, 3, 4])
        self.assertEqual(report.at_risk, [10, 7, 2])

        curve_a = report.curve("A")
        curve_b = report.curve("B")
        self.assertAlmostEqual(curve_a.at(1), 0.2, delta=1e-15)
        self.assertAlmostEqual(curve_a.at(2), 0.2, delta=1e-15)
        self.assertAlmostEqual(curve_a.at(4), 3 / 7, delta=1e-15)
        self.assertAlmostEqual(curve_b.at(2), 12 / 35, delta=1e-15)
        self.assertAlmostEqual(curve_b.at(4), 12 / 35, delta=1e-15)
        self.assertAlmostEqual(report.overall_at(1), 0.2, delta=1e-15)
        self.assertAlmostEqual(report.overall_at(2), 19 / 35, delta=1e-15)
        self.assertAlmostEqual(report.overall_at(4), 27 / 35, delta=1e-15)

        for index, _ in enumerate(report.times):
            type_sum = sum(report.cause_values[cause][index] for cause in report.event_types)
            self.assertLessEqual(type_sum, report.overall_risk[index] + 1e-12)
            self.assertAlmostEqual(type_sum, report.overall_risk[index], delta=1e-12)

    def test_all_causes_tied_at_one_time_remain_conserved(self) -> None:
        records = [(1, "A"), (1, "A"), (1, "B"), (1, "B"), (1, 0)]
        report = compute_cif(records)

        self.assertEqual(report.times, [1])
        self.assertAlmostEqual(report.curve("A").values[0], 0.4, delta=1e-15)
        self.assertAlmostEqual(report.curve("B").values[0], 0.4, delta=1e-15)
        self.assertAlmostEqual(report.overall_risk[0], 0.8, delta=1e-15)
        self.assertLessEqual(
            report.cause_values["A"][0] + report.cause_values["B"][0],
            report.overall_risk[0] + 1e-12,
        )
        self.assertEqual(len(report.tie_groups), 1)
        self.assertEqual(report.tie_groups[0]["active_cause_count"], 2)
        self.assertEqual(report.overlap_pairs[0]["type_a"], "A")
        self.assertEqual(report.overlap_pairs[0]["type_b"], "B")
        self.assertEqual(report.overlap_pairs[0]["shared_time_points"], 1)

    def test_censoring_at_same_time_is_not_an_event(self) -> None:
        records = [
            {"time": 1, "event_type": "A"},
            {"time": 1, "event_type": "B"},
            {"time": 1, "event_type": "A", "censored": True},
            {"time": 2, "type": "A", "observed": False},
            {"time": 2, "cause": "B", "censored": False},
        ]
        report = compute_cif(records)

        self.assertEqual(report.event_types, ["A", "B"])
        self.assertEqual(report.event_count, 3)
        self.assertEqual(report.censor_count, 2)
        self.assertAlmostEqual(report.curve("A").at(1), 0.2, delta=1e-15)
        self.assertAlmostEqual(report.curve("A").at(2), 0.2, delta=1e-15)
        self.assertAlmostEqual(report.curve("B").at(1), 0.2, delta=1e-15)
        self.assertAlmostEqual(report.curve("B").at(2), 0.5, delta=1e-15)
        self.assertAlmostEqual(report.overall_at(1), 0.4, delta=1e-15)
        self.assertAlmostEqual(report.overall_at(2), 0.7, delta=1e-15)


class EmptyAndZeroTypeTests(unittest.TestCase):
    def test_empty_accumulator_returns_clear_empty_state(self) -> None:
        report = CompetingRiskAccumulator().result()
        self.assertEqual(report.n_subjects, 0)
        self.assertEqual(report.times, [])
        zero_curve = report.curve(0)
        self.assertIn(zero_curve.status, {"censored_type", "no_data"})
        self.assertEqual(zero_curve.points, [])
        self.assertEqual(zero_curve.at(100), 0.0)
        missing = report.curve("never_observed")
        self.assertEqual(missing.status, "empty")
        self.assertEqual(missing.values, [])

    def test_only_zero_type_is_censor_by_default(self) -> None:
        report = compute_cif([(1, 0), (2, "0"), (3, None), (4, "")])
        self.assertEqual(report.event_types, [])
        self.assertEqual(report.event_count, 0)
        self.assertEqual(report.censor_count, 4)
        self.assertEqual(report.times, [])
        self.assertEqual(report.curve(0).status, "censored_type")
        self.assertEqual(report.curve("0").status, "censored_type")

    def test_single_letter_c_can_be_an_event_cause(self) -> None:
        report = compute_cif([(1, "A"), (1, "C"), (1, 0)])
        self.assertEqual(report.event_types, ["A", "C"])
        self.assertEqual(report.censor_count, 1)
        self.assertAlmostEqual(report.curve("C").at(1), 1 / 3, delta=1e-15)
        self.assertAlmostEqual(report.overall_at(1), 2 / 3, delta=1e-15)

    def test_single_letter_c_can_be_declared_censor(self) -> None:
        acc = CompetingRiskAccumulator(censor_labels={0, "C"})
        report = acc.update([(1, "A"), (1, "C")]).result()
        self.assertEqual(report.event_types, ["A"])
        self.assertEqual(report.censor_count, 1)
        self.assertAlmostEqual(report.curve("A").at(1), 0.5, delta=1e-15)

    def test_zero_can_be_a_real_cause_when_configured(self) -> None:
        acc = CompetingRiskAccumulator(zero_type_policy="cause")
        report = acc.update([(1, 0), (2, 0)]).result()
        self.assertEqual(report.event_types, [0])
        self.assertEqual(report.curve(0).status, "ok")
        self.assertEqual(report.curve(0).values, [0.5, 1.0])
        self.assertAlmostEqual(report.overall_risk[-1], 1.0, delta=1e-15)

    def test_empty_type_policy_error(self) -> None:
        acc = CompetingRiskAccumulator(empty_type_policy="error")
        with self.assertRaises(Exception):
            acc.update([(1, None)])


class ChunkMergeAndOrderTests(unittest.TestCase):
    def _random_records(self, seed: int = 7) -> list[tuple[int, object]]:
        rng = random.Random(seed)
        labels = ["A", "B", "C", 0, None, "", "censor"]
        return [(rng.randint(1, 18), rng.choice(labels)) for _ in range(600)]

    def test_chunk_boundaries_and_order_do_not_change_report(self) -> None:
        records = self._random_records()
        expected = compute_cif(records).as_dict()

        sizes = [1, 3, 17, 64, 250, 1000]
        chunks: list[list[tuple[int, object]]] = []
        start = 0
        for size in sizes:
            chunks.append(records[start : start + size])
            start += size
        chunks.append(records[start:])

        chunked = CompetingRiskAccumulator().update_chunks(chunks).result().as_dict()
        self.assertEqual(chunked, expected)

        rng = random.Random(11)
        shuffled = records[:]
        rng.shuffle(shuffled)
        shuffled_report = compute_cif(shuffled).as_dict()
        self.assertEqual(shuffled_report, expected)

    def test_merge_accumulators_is_associative(self) -> None:
        records = self._random_records(9)
        first = CompetingRiskAccumulator().update(records[:211])
        second = CompetingRiskAccumulator().update(records[211:430])
        third = CompetingRiskAccumulator().update(records[430:])
        merged = CompetingRiskAccumulator().merge(first).merge(second).merge(third)
        self.assertEqual(merged.result().as_dict(), compute_cif(records).as_dict())


class DifferentialReferenceTests(unittest.TestCase):
    def test_random_cases_match_exact_rational_reference(self) -> None:
        for seed in range(24):
            rng = random.Random(1000 + seed)
            records: list[tuple[int, object]] = []
            for _ in range(rng.randint(1, 140)):
                draw = rng.random()
                if draw < 0.14:
                    kind: object = 0
                elif draw < 0.23:
                    kind = rng.choice([None, "", "censor", "C"])
                else:
                    kind = rng.choice(["A", "B", "C"])
                records.append((rng.randint(1, 14), kind))

            report = compute_cif(records)
            reference = exact_reference(records)

            self.assertEqual(report.times, reference["times"], seed)
            self.assertEqual(report.event_types, reference["causes"], seed)
            for index, time in enumerate(report.times):
                self.assertAlmostEqual(
                    report.overall_risk[index],
                    reference["overall_risk"][index],
                    delta=1e-12,
                    msg=f"overall seed={seed} time={time}",
                )
                for cause in report.event_types:
                    self.assertAlmostEqual(
                        report.cause_values[cause][index],
                        reference["cause_values"][cause][index],
                        delta=1e-12,
                        msg=f"cause={cause} seed={seed} time={time}",
                    )
                type_sum = sum(report.cause_values[cause][index] for cause in report.event_types)
                self.assertLessEqual(
                    type_sum, report.overall_risk[index] + 1e-12, msg=f"conservation seed={seed}"
                )
                self.assertGreaterEqual(report.overall_risk[index], -1e-12)
                self.assertLessEqual(report.overall_risk[index], 1.0 + 1e-12)


class CLITests(unittest.TestCase):
    def test_cli_compute_writes_json_report(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            input_path = Path(temp_dir) / "records.jsonl"
            output_path = Path(temp_dir) / "report.json"
            input_path.write_text(
                "\n".join(
                    [
                        json.dumps([1, "A"]),
                        json.dumps([1, "B"]),
                        json.dumps([1, 0]),
                        json.dumps({"time": 2, "event_type": "A"}),
                    ]
                ),
                encoding="utf-8",
            )
            completed = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "competing_risks",
                    "compute",
                    "--input",
                    str(input_path),
                    "--output",
                    str(output_path),
                ],
                cwd=ROOT,
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertIn("wrote", completed.stdout)
            payload = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["event_types"], ["A", "B"])
            self.assertEqual(payload["censor_count"], 1)
            self.assertAlmostEqual(payload["overall_risk"][0], 0.5, delta=1e-12)
            self.assertAlmostEqual(payload["overall_risk"][-1], 1.0, delta=1e-12)


if __name__ == "__main__":
    unittest.main()
