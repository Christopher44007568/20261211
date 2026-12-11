from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from state_transitions import (
    Shard,
    TransitionCounter,
    compute_transitions,
)
from state_transitions.cli import main as cli_main
from state_transitions.io import add_document, add_observation_records
from state_transitions.reference import compare_reports, reference_transition_counts


class HandCalculatedMatrixTests(unittest.TestCase):
    def test_exact_counts_and_probabilities(self) -> None:
        report = compute_transitions([["A", "A", "B", "A", "C", "B"]])

        expected_counts = {
            ("A", "A"): 1,
            ("A", "B"): 1,
            ("A", "C"): 1,
            ("B", "A"): 1,
            ("C", "B"): 1,
        }
        actual = {(edge.source, edge.target): edge.count for edge in report.edges}
        self.assertEqual(actual, expected_counts)
        self.assertEqual(report.transition_count, 5)
        self.assertEqual(report.distinct_edge_count, 5)

        self.assertAlmostEqual(report.probability("A", "A"), 1 / 3)
        self.assertAlmostEqual(report.probability("A", "B"), 1 / 3)
        self.assertAlmostEqual(report.probability("A", "C"), 1 / 3)
        self.assertEqual(report.probability("B", "A"), 1.0)
        self.assertEqual(report.probability("C", "B"), 1.0)
        self.assertEqual(sum(report.row_probabilities("A").values()), 1.0)

    def test_single_observation_has_no_edge(self) -> None:
        report = compute_transitions([["ONLY"]])
        self.assertEqual(report.state_count, 1)
        self.assertEqual(report.distinct_edge_count, 0)
        self.assertEqual(report.transition_count, 0)
        self.assertEqual(report.count_matrix["ONLY"]["ONLY"], 0)
        self.assertIsNone(report.probability("ONLY", "ONLY"))
        self.assertEqual(
            report.confidence_rows["ONLY"]["confidence_status"],
            "no_outgoing_transitions",
        )

    def test_repeated_single_state_counts_only_self_loops(self) -> None:
        report = compute_transitions([["SAME", "SAME", "SAME"]])
        self.assertEqual(report.edge_count_for("SAME", "SAME"), 2)
        self.assertEqual(report.probability("SAME", "SAME"), 1.0)
        self.assertNotIn("OTHER", report.states)

    def test_empty_sequence_and_empty_counter(self) -> None:
        empty_report = compute_transitions([[]])
        self.assertEqual(empty_report.status, "empty_transitions")
        self.assertEqual(empty_report.state_count, 0)
        self.assertEqual(empty_report.edges, [])

        counter = TransitionCounter()
        counter.add_shard(Shard())
        counter.add_shard(Shard(sequences=[], mapping={"unused": "UNUSED"}))
        report = counter.report()
        self.assertEqual(report.status, "empty_transitions")
        self.assertEqual(report.shard_count, 2)
        self.assertEqual(report.state_count, 0)


class MissingStateTests(unittest.TestCase):
    def test_missing_breaks_adjacency_and_is_not_default_state(self) -> None:
        counter = TransitionCounter()
        counter.add_sequence(["A", "B", None, "C", "A"])
        report = counter.report()

        self.assertEqual(report.missing_count, 1)
        self.assertEqual(report.edge_count_for("A", "B"), 1)
        self.assertEqual(report.edge_count_for("C", "A"), 1)
        self.assertEqual(report.distinct_edge_count, 2)
        self.assertNotIn(None, report.states)
        self.assertNotIn("UNKNOWN", report.states)
        for edge in report.edges:
            self.assertIsNotNone(edge.source)
            self.assertIsNotNone(edge.target)

    def test_empty_and_whitespace_missing_tokens(self) -> None:
        for missing in ("", "   ", "缺失", "unknown", float("nan")):
            with self.subTest(missing=missing):
                counter = TransitionCounter()
                counter.add_sequence(["A", missing, "B"])
                report = counter.report()
                self.assertEqual(report.distinct_edge_count, 0)
                self.assertEqual(report.missing_count, 1)

    def test_error_policy_rejects_missing(self) -> None:
        counter = TransitionCounter(missing_policy="error")
        with self.assertRaisesRegex(Exception, "missing state"):
            counter.add_sequence(["A", None, "B"])

    def test_explicit_policy_keeps_distinct_missing_state(self) -> None:
        counter = TransitionCounter(missing_policy="explicit")
        counter.add_sequence(["A", None, "B"])
        report = counter.report()
        self.assertEqual(report.edge_count_for("A", None), 1)
        self.assertEqual(report.edge_count_for(None, "B"), 1)
        self.assertIn(None, report.states)

    def test_custom_missing_value_is_not_assigned_default(self) -> None:
        counter = TransitionCounter(missing_values={-1})
        counter.add_sequence(["A", -1, "B"])
        report = counter.report()
        self.assertEqual(report.missing_count, 1)
        self.assertEqual(report.distinct_edge_count, 0)
        self.assertNotIn(-1, report.states)

    def test_generator_with_missing_uses_fallback_without_losing_items(self) -> None:
        def sequence():
            yield "A"
            yield None
            yield "B"
            yield "C"

        counter = TransitionCounter()
        counter.add_sequence(sequence())
        report = counter.report()
        self.assertEqual(report.missing_count, 1)
        self.assertEqual(report.edge_count_for("B", "C"), 1)
        self.assertEqual(report.edge_count_for("A", "B"), 0)
        self.assertEqual(report.distinct_edge_count, 1)


class MappingAndRenameTests(unittest.TestCase):
    def test_shard_mapping_aligns_equivalent_labels(self) -> None:
        counter = TransitionCounter()
        counter.add_shard(
            Shard(
                sequences=[["x", "y", "x"]],
                mapping={"x": "A", "y": "B"},
                shard_id="renamed-shard",
            )
        )
        counter.add_sequence(["A", "B", "A"])
        report = counter.report()
        self.assertEqual(report.edge_count_for("A", "B"), 2)
        self.assertEqual(report.edge_count_for("B", "A"), 2)
        self.assertNotIn("x", report.states)
        self.assertNotIn("y", report.states)

    def test_same_raw_name_can_have_different_shard_maps(self) -> None:
        counter = TransitionCounter()
        counter.add_shard(
            Shard(
                sequences=[["x", "y"]],
                mapping={"x": "A", "y": "C"},
                shard_id="shard-a",
            )
        )
        counter.add_shard(
            Shard(
                sequences=[["x", "z"]],
                mapping={"x": "B", "z": "C"},
                shard_id="shard-b",
            )
        )
        report = counter.report()
        self.assertEqual(report.edge_count_for("A", "C"), 1)
        self.assertEqual(report.edge_count_for("B", "C"), 1)
        self.assertEqual(report.edge_count_for("A", "B"), 0)
        self.assertEqual(report.row_totals["C"], 0)

    def test_rename_does_not_change_counts_or_probabilities(self) -> None:
        report = compute_transitions([["A", "B", "A", "C", "B", "A"]])
        renamed = report.renamed({"A": "alpha", "B": "beta", "C": "gamma"})

        self.assertEqual(renamed.edge_count_for("alpha", "beta"), report.edge_count_for("A", "B"))
        self.assertEqual(
            renamed.edge_count_for("beta", "alpha"),
            report.edge_count_for("B", "A"),
        )
        self.assertAlmostEqual(
            renamed.probability("alpha", "beta"),
            report.probability("A", "B"),
        )
        self.assertAlmostEqual(
            renamed.probability("beta", "alpha"),
            report.probability("B", "A"),
        )
        self.assertEqual(renamed.transition_count, report.transition_count)
        self.assertEqual(renamed.distinct_edge_count, report.distinct_edge_count)

    def test_one_to_many_rename_collision_requires_explicit_merge(self) -> None:
        report = compute_transitions([["A", "B"]])
        with self.assertRaises(Exception):
            report.renamed({"A": "X", "B": "X"})
        merged = report.renamed({"A": "X", "B": "X"}, collapse=True)
        self.assertEqual(merged.edge_count_for("X", "X"), 1)
        self.assertEqual(merged.probability("X", "X"), 1.0)

    def test_collapsing_rename_aggregates_each_real_edge_once(self) -> None:
        report = compute_transitions([["A", "B"], ["A", "C"]], min_row_support=1)
        merged = report.renamed({"A": "X", "B": "Y", "C": "Y"}, collapse=True)
        self.assertEqual(merged.edge_count_for("X", "Y"), 2)
        self.assertEqual(merged.probability("X", "Y"), 1.0)
        self.assertEqual(len(merged.edges), 1)
        self.assertEqual(merged.edges[0].count, 2)


class ShardRecoveryAndOrderTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temp_directory = tempfile.TemporaryDirectory()
        self._tmpdir = self._temp_directory.name

    def tearDown(self) -> None:
        self._temp_directory.cleanup()

    def test_shard_order_and_merge_do_not_change_report(self) -> None:
        sequences = [
            ["A", "B", "A"],
            ["B", "C", "B"],
            ["C", "A", "C"],
        ]
        expected = compute_transitions(sequences)

        first = TransitionCounter()
        first.add_sequences(sequences[:2])
        second = TransitionCounter()
        second.add_sequences(sequences[2:])
        merged = first.merge(second)
        actual = merged.report()

        self.assertEqual(
            {(e.source, e.target): e.count for e in actual.edges},
            {(e.source, e.target): e.count for e in expected.edges},
        )
        for edge in expected.edges:
            self.assertAlmostEqual(actual.probability(edge.source, edge.target), edge.probability)

    def test_split_sequence_uses_recovery_point_for_boundary_edge(self) -> None:
        full = ["A", "B", "C", "D", "A"]
        counter = TransitionCounter()
        counter.add_shard(Shard(sequences=[full[:3]], shard_id="part-1"))
        counter.add_shard(
            Shard(
                sequences=[full[3:]],
                prefixes={0: full[2]},
                shard_id="part-2",
            )
        )
        report = counter.report()
        expected = compute_transitions([full])
        self.assertEqual(
            {(e.source, e.target): e.count for e in report.edges},
            {(e.source, e.target): e.count for e in expected.edges},
        )
        self.assertEqual(report.edge_count_for("C", "D"), 1)

    def test_checkpoint_restores_counts_and_allows_recovery_continuation(self) -> None:
        full = ["A", "B", "C", "D", "A", "B"]
        first = TransitionCounter()
        first.add_sequence(full[:3])
        checkpoint_path = Path(self._tmpdir) / "checkpoint.json"
        first.save_checkpoint(checkpoint_path)

        restored = TransitionCounter.from_checkpoint(checkpoint_path)
        restored.add_sequence(full[3:], resume_from=full[2])
        actual = restored.report()
        expected = compute_transitions([full])

        self.assertEqual(
            actual.as_dict()["count_matrix"],
            expected.as_dict()["count_matrix"],
        )
        self.assertEqual(
            TransitionCounter.from_checkpoint(first.to_checkpoint()).report().as_dict()["edges"],
            first.report().as_dict()["edges"],
        )

    def test_duplicate_event_id_is_not_counted_twice(self) -> None:
        counter = TransitionCounter()
        counter.add_transition("A", "B", event_id="edge-1")
        counted = counter.add_transition("A", "B", event_id="edge-1")
        self.assertEqual(counted, 0)
        report = counter.report()
        self.assertEqual(report.edge_count_for("A", "B"), 1)
        self.assertEqual(report.duplicate_event_count, 1)


class SimultaneousAndRecordTests(unittest.TestCase):
    def test_simultaneous_direct_transition_records_are_all_counted(self) -> None:
        document = [
            {"from_state": "A", "to_state": "B", "timestamp": 1, "batch": "same-time"},
            {"source": "A", "target": "B", "timestamp": 1, "batch": "same-time"},
            {"from": "B", "to": "C", "timestamp": 1, "batch": "same-time"},
        ]
        counter = TransitionCounter()
        add_document(counter, document)
        report = counter.report()
        self.assertEqual(report.edge_count_for("A", "B"), 2)
        self.assertEqual(report.edge_count_for("B", "C"), 1)
        self.assertEqual(report.transition_count, 3)

    def test_observation_records_are_grouped_and_position_sorted(self) -> None:
        records = [
            {"sequence_id": "s1", "state": "A", "position": 3},
            {"sequence_id": "s1", "state": "C", "position": 2},
            {"sequence_id": "s1", "state": "B", "position": 1},
        ]
        counter = TransitionCounter()
        add_observation_records(counter, records)
        report = counter.report()
        self.assertEqual(report.edge_count_for("B", "C"), 1)
        self.assertEqual(report.edge_count_for("C", "A"), 1)
        self.assertEqual(report.edge_count_for("A", "B"), 0)

    def test_wilson_confidence_interval_is_deterministic(self) -> None:
        report = compute_transitions([["A"] * 101], min_row_support=30)
        edge = report.edges[0]
        self.assertEqual(edge.count, 100)
        self.assertAlmostEqual(edge.probability, 1.0)
        self.assertGreater(edge.confidence_lower, 0.95)
        self.assertEqual(edge.confidence_upper, 1.0)
        self.assertEqual(edge.confidence_status, "supported")


class DifferentialReferenceTests(unittest.TestCase):
    def test_random_sequences_match_exact_plain_reference(self) -> None:
        import random

        rng = random.Random(50061)
        labels = ["A", "B", "C", "D", "E"]
        for case_index in range(100):
            sequence_count = rng.randint(1, 8)
            sequences = []
            for _ in range(sequence_count):
                length = rng.randint(1, 40)
                sequence = []
                for _ in range(length):
                    choice = rng.random()
                    if choice < 0.08:
                        sequence.append(None)
                    elif choice < 0.12:
                        sequence.append("")
                    else:
                        sequence.append(rng.choice(labels))
                sequences.append(sequence)

            report = compute_transitions(sequences, missing_policy="break")
            expected_edges, expected_totals, _, expected_missing = reference_transition_counts(
                sequences, missing_policy="break"
            )
            errors = compare_reports(report, expected_edges, expected_totals)
            self.assertEqual(errors, [], msg=f"case {case_index}: {errors[:3]}")
            self.assertEqual(report.missing_count, expected_missing)

    def test_random_shard_mapping_equivalence(self) -> None:
        import random

        rng = random.Random(60061)
        canonical = ["S0", "S1", "S2", "S3"]
        raw_names = ["x", "y", "z", "w"]
        sequences = [[rng.choice(canonical) for _ in range(rng.randint(2, 50))] for _ in range(30)]
        expected = compute_transitions(sequences)

        counter = TransitionCounter()
        for shard_index, start in enumerate(range(0, len(sequences), 5)):
            chunk = sequences[start : start + 5]
            raw_chunk = [[raw_names[canonical.index(state)] for state in sequence] for sequence in chunk]
            mapping = dict(zip(raw_names, canonical))
            counter.add_shard(
                Shard(sequences=raw_chunk, mapping=mapping, shard_id=f"shard-{shard_index}")
            )
        actual = counter.report()
        self.assertEqual(
            {(e.source, e.target): e.count for e in actual.edges},
            {(e.source, e.target): e.count for e in expected.edges},
        )


class CliTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmpdir = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_cli_compute_jsonl_writes_report(self) -> None:
        input_path = self.tmpdir / "sequences.jsonl"
        input_path.write_text(
            '\n'.join(
                [
                    json.dumps(["A", "B", "A"]),
                    json.dumps({"states": ["B", "C"], "mapping": {"B": "B", "C": "C"}}),
                    json.dumps({"from_state": "C", "to_state": "A"}),
                ]
            ),
            encoding="utf-8",
        )
        output_path = self.tmpdir / "report.json"
        return_code = cli_main(
            ["compute", "--input", str(input_path), "--output", str(output_path)]
        )
        self.assertEqual(return_code, 0)
        report = json.loads(output_path.read_text(encoding="utf-8"))
        self.assertEqual(report["count_matrix"]["A"]["B"], 1)
        self.assertEqual(report["count_matrix"]["B"]["A"], 1)
        self.assertEqual(report["count_matrix"]["B"]["C"], 1)
        self.assertEqual(report["count_matrix"]["C"]["A"], 1)


if __name__ == "__main__":
    unittest.main()
