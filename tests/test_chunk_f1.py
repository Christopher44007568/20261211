from __future__ import annotations

import json
import random
import tempfile
import unittest
from pathlib import Path

from chunk_f1 import (
    ChunkF1Aggregator,
    Entity,
    evaluate_chunks,
    evaluate_entity_lists,
    evaluate_sequence,
)
from chunk_f1.cli import main as cli_main


def split_chunks(labels, cuts):
    return [
        {
            "sequence_id": "seq",
            "start": left,
            "gold_labels": labels[left:right],
            "pred_labels": labels[left:right],
        }
        for left, right in zip(cuts, cuts[1:])
    ]


class ChunkF1CorrectnessTests(unittest.TestCase):
    def test_cross_boundary_entities_keep_original_identity(self):
        gold = [
            "B-PER", "I-PER", "O", "O",
            "B-LOC", "I-LOC", "I-LOC", "O",
        ]
        # Cuts deliberately split both entities: after token 1 and after 5.
        cuts = [0, 2, 5, 8]
        chunks = split_chunks(gold, cuts)

        report, audit = evaluate_chunks(chunks, audit=True)
        self.assertEqual(report.gold_entities, 2)
        self.assertEqual(report.predicted_entities, 2)
        self.assertEqual(report.true_positives, 2)
        self.assertAlmostEqual(report.f1, 1.0)
        self.assertEqual(
            sorted(entity.key for entity in audit[0].matched),
            [
                ("seq", 0, 2, "PER"),
                ("seq", 4, 7, "LOC"),
            ],
        )

        aggregator = ChunkF1Aggregator(record_audit=True)
        for chunk in chunks:
            aggregator.add_chunk(chunk)
        streamed = aggregator.finish()
        self.assertEqual(
            (streamed.gold_entities, streamed.predicted_entities, streamed.true_positives),
            (2, 2, 2),
        )
        matched_keys = [
            entity.key
            for group_audit in aggregator.audits()
            for entity in group_audit.matched
        ]
        self.assertEqual(
            sorted(matched_keys),
            [
                ("seq", 0, 2, "PER"),
                ("seq", 4, 7, "LOC"),
            ],
        )

    def test_every_token_chunking_matches_full_sequence(self):
        labels = [
            "B-PER", "I-PER", "I-PER", "O",
            "B-ORG", "I-ORG", "O",
            "B-LOC", "O",
        ]
        reference = evaluate_sequence(labels, labels, sequence_id="seq")
        aggregator = ChunkF1Aggregator()
        for index, label in enumerate(labels):
            aggregator.add(
                [label],
                [label],
                sequence_id="seq",
                start=index,
                chunk_id=f"token-{index}",
            )
        streamed = aggregator.finish()
        self.assertEqual(
            (streamed.gold_entities, streamed.predicted_entities, streamed.true_positives),
                         (reference.gold_entities, reference.predicted_entities, reference.true_positives))
        self.assertAlmostEqual(streamed.f1, reference.f1)

    def test_type_error_is_not_a_hit(self):
        gold = ["B-PER", "I-PER", "O"]
        predicted = ["B-LOC", "I-LOC", "O"]
        reference, audit = evaluate_sequence(
            gold,
            predicted,
            sequence_id="typed",
            audit=True,
        )
        self.assertEqual(reference.gold_entities, 1)
        self.assertEqual(reference.predicted_entities, 1)
        self.assertEqual(reference.true_positives, 0)
        self.assertEqual(reference.precision, 0.0)
        self.assertEqual(reference.recall, 0.0)
        self.assertEqual(reference.f1, 0.0)
        self.assertEqual(len(audit.type_mismatches), 1)
        mismatch = audit.type_mismatches[0]
        self.assertEqual((mismatch.sequence_id, mismatch.start, mismatch.end), ("typed", 0, 2))
        self.assertEqual(mismatch.gold_labels, ("PER",))
        self.assertEqual(mismatch.predicted_labels, ("LOC",))

        aggregator = ChunkF1Aggregator()
        for index, (gold_tag, pred_tag) in enumerate(zip(gold, predicted)):
            aggregator.add([gold_tag], [pred_tag], sequence_id="typed", start=index)
        streamed = aggregator.finish()
        self.assertEqual(streamed.true_positives, 0)
        self.assertEqual(streamed.f1, 0.0)

    def test_duplicate_exact_entities_count_once(self):
        entity = Entity("doc", 3, 7, "PER")
        report = evaluate_entity_lists([entity, entity, entity], [entity, entity])
        self.assertEqual(report.gold_entities, 1)
        self.assertEqual(report.predicted_entities, 1)
        self.assertEqual(report.true_positives, 1)
        self.assertEqual(report.f1, 1.0)

        _, audit = evaluate_sequence(
            None,
            None,
            gold_entities=[entity, entity],
            pred_entities=[entity],
            audit=True,
        )
        self.assertEqual(audit.duplicate_gold_keys, 1)
        self.assertEqual(audit.duplicate_predicted_keys, 0)

    def test_repeated_chunk_id_is_idempotent(self):
        labels = ["B-PER", "I-PER", "O", "B-LOC", "I-LOC", "O"]
        chunk = {
            "sequence_id": "seq",
            "start": 0,
            "chunk_id": "same-chunk",
            "gold_labels": labels,
            "pred_labels": labels,
        }
        aggregator = ChunkF1Aggregator(deduplicate_chunk_ids=True)
        aggregator.add_chunk(chunk)
        aggregator.add_chunk(dict(chunk))
        report = aggregator.finish()
        self.assertEqual(report.gold_entities, 2)
        self.assertEqual(report.predicted_entities, 2)
        self.assertEqual(report.true_positives, 2)

    def test_missing_labels_are_outside_tokens(self):
        labels_with_missing = ["B-PER", None, "", "O", "B-LOC", None]
        explicit_outside = ["B-PER", "O", "O", "O", "B-LOC", "O"]
        reference_missing = evaluate_sequence(labels_with_missing, labels_with_missing)
        reference_outside = evaluate_sequence(explicit_outside, explicit_outside)
        self.assertEqual(
            (
                reference_missing.gold_entities,
                reference_missing.predicted_entities,
                reference_missing.true_positives,
            ),
            (
                reference_outside.gold_entities,
                reference_outside.predicted_entities,
                reference_outside.true_positives,
            ),
        )
        self.assertEqual(reference_missing.gold_entities, 2)

        aggregator = ChunkF1Aggregator()
        for index, tag in enumerate(labels_with_missing):
            aggregator.add([tag], [tag], start=index)
        streamed = aggregator.finish()
        self.assertEqual(streamed.gold_entities, 2)
        self.assertEqual(streamed.true_positives, 2)

    def test_bioes_boundary_stitching(self):
        gold = ["B-PER", "I-PER", "E-PER", "O", "S-LOC"]
        cuts = [0, 1, 3, 5]
        chunks = split_chunks(gold, cuts)
        reference = evaluate_sequence(gold, gold, scheme="bioes")
        aggregator = ChunkF1Aggregator(scheme="bioes")
        for chunk in chunks:
            aggregator.add_chunk(chunk)
        streamed = aggregator.finish()
        self.assertEqual(reference.gold_entities, 2)
        self.assertEqual(streamed.gold_entities, 2)
        self.assertEqual(streamed.true_positives, 2)
        report, audit = evaluate_chunks(chunks, scheme="bioes", audit=True)
        self.assertEqual(
            sorted((entity.start, entity.end, entity.label) for entity in audit[0].matched),
            [(0, 3, "PER"), (4, 5, "LOC")],
        )

    def test_interleaved_sequences_keep_identity(self):
        gold_a = ["B-PER", "I-PER", "O"]
        gold_b = ["B-LOC", "I-LOC", "O"]
        chunks = [
            {"sequence_id": "A", "start": 0, "gold_labels": gold_a[:1], "pred_labels": gold_a[:1]},
            {"sequence_id": "B", "start": 0, "gold_labels": gold_b[:1], "pred_labels": gold_b[:1]},
            {"sequence_id": "A", "start": 1, "gold_labels": gold_a[1:2], "pred_labels": gold_a[1:2]},
            {"sequence_id": "B", "start": 1, "gold_labels": gold_b[1:2], "pred_labels": gold_b[1:2]},
            {"sequence_id": "A", "start": 2, "gold_labels": gold_a[2:], "pred_labels": gold_a[2:]},
            {"sequence_id": "B", "start": 2, "gold_labels": gold_b[2:], "pred_labels": gold_b[2:]},
        ]
        aggregator = ChunkF1Aggregator()
        for chunk in chunks:
            aggregator.add_chunk(chunk)
        report = aggregator.finish()
        self.assertEqual(report.sequences, 2)
        self.assertEqual(report.gold_entities, 2)
        self.assertEqual(report.true_positives, 2)
        self.assertEqual(set(report.by_label), {"PER", "LOC"})

    def test_known_precision_recall_f1_counts(self):
        gold = [
            Entity("s", 0, 1, "PER"),
            Entity("s", 2, 3, "LOC"),
            Entity("s", 4, 5, "ORG"),
        ]
        predicted = [
            Entity("s", 0, 1, "PER"),
            Entity("s", 2, 3, "LOC"),
            Entity("s", 4, 5, "PER"),
            Entity("s", 6, 7, "MISC"),
        ]
        report = evaluate_entity_lists(gold, predicted)
        self.assertEqual((report.true_positives, report.gold_entities, report.predicted_entities), (2, 3, 4))
        self.assertAlmostEqual(report.precision, 0.5)
        self.assertAlmostEqual(report.recall, 2 / 3)
        self.assertAlmostEqual(report.f1, 4 / 7)

    def test_flexible_input_shapes(self):
        labels = ["B-PER", "I-PER", "O"]
        aggregator = ChunkF1Aggregator()
        aggregator.add_chunk(("s", 0, labels[:1], labels[:1]))
        aggregator.add_chunk(("s", 1, labels[1:2], labels[1:2]))
        aggregator.add_chunk(
            {
                "doc_id": "s",
                "offset": 2,
                "true_labels": labels[2:],
                "predicted_labels": labels[2:],
            }
        )
        report = aggregator.finish()
        self.assertEqual(report.true_positives, 1)

        entity_report = evaluate_entity_lists(
            [{"sequence_id": "x", "start": 1, "end": 3, "type": "PER"}],
            [( "x", 1, 3, "PER")],
        )
        self.assertEqual(entity_report.true_positives, 1)

    def test_convenience_aliases_and_context(self):
        labels = ["B-PER", "I-PER", "O", "B-LOC", "I-LOC", "O"]
        aggregator = ChunkF1Aggregator()
        aggregator.add(
            {
                "sequence_id": "alias",
                "start": 0,
                "gold_labels": labels[:3],
                "pred_labels": labels[:3],
            }
        )
        aggregator.update(
            {
                "sequence_id": "alias",
                "start": 3,
                "gold_labels": labels[3:],
                "pred_labels": labels[3:],
            }
        )
        report = aggregator.score()
        self.assertEqual((report.gold_entities, report.true_positives), (2, 2))

        with ChunkF1Aggregator() as context_aggregator:
            context_aggregator.add(labels[:3], labels[:3], sequence_id="context", start=0)
            context_aggregator.add(labels[3:], labels[3:], sequence_id="context", start=3)
        self.assertEqual(context_aggregator.report().true_positives, 2)

    def test_empty_inputs_do_not_raise(self):
        report = evaluate_sequence([], [])
        self.assertEqual(report.gold_entities, 0)
        self.assertEqual(report.predicted_entities, 0)
        aggregator = ChunkF1Aggregator()
        self.assertEqual(aggregator.finish().gold_entities, 0)


class RandomDifferentialTests(unittest.TestCase):
    def test_random_chunk_partitions_match_reference(self):
        rng = random.Random(50073)
        types = ["PER", "LOC", "ORG", "MISC"]
        for trial in range(250):
            n = rng.randrange(0, 220)
            gold: list[str] = []
            while len(gold) < n:
                if rng.random() < 0.68:
                    length = min(rng.randint(1, 8), n - len(gold))
                    label_type = rng.choice(types)
                    gold.append(f"B-{label_type}")
                    gold.extend(f"I-{label_type}" for _ in range(length - 1))
                else:
                    gold.append("O")
            gold = gold[:n]

            predicted = []
            for tag in gold:
                roll = rng.random()
                if tag.startswith("B-") and roll < 0.12:
                    predicted.append(f"B-{rng.choice(types)}")
                elif tag.startswith("I-") and roll < 0.12:
                    predicted.append(f"I-{rng.choice(types)}")
                elif tag == "O" and roll < 0.08:
                    predicted.append(rng.choice(["B-PER", "I-LOC", "B-ORG"]))
                elif roll < 0.02:
                    predicted.append(None)
                else:
                    predicted.append(tag)
            gold = [None if rng.random() < 0.02 else tag for tag in gold]

            scheme = rng.choice(["auto", "bio", "bioes"])
            reference = evaluate_sequence(gold, predicted, scheme=scheme)
            cut_count = rng.randrange(1, 9)
            cuts = sorted({0, n, *(rng.randrange(n + 1) for _ in range(cut_count))})
            chunks = [
                {
                    "sequence_id": "random",
                    "start": left,
                    "gold_labels": gold[left:right],
                    "pred_labels": predicted[left:right],
                }
                for left, right in zip(cuts, cuts[1:])
            ]
            aggregator = ChunkF1Aggregator(scheme=scheme)
            for chunk in chunks:
                aggregator.add_chunk(chunk)
            streamed = aggregator.finish()
            self.assertEqual(
                (
                    streamed.gold_entities,
                    streamed.predicted_entities,
                    streamed.true_positives,
                    round(streamed.f1, 12),
                ),
                (
                    reference.gold_entities,
                    reference.predicted_entities,
                    reference.true_positives,
                    round(reference.f1, 12),
                ),
                msg=f"trial={trial}, cuts={cuts}, gold={gold}, pred={predicted}",
            )
            reassembled = evaluate_chunks(chunks, scheme=scheme)
            self.assertEqual(reassembled.to_dict()["f1"], reference.f1)


class CliTests(unittest.TestCase):
    def test_eval_cli_parity_and_bench_cli(self):
        labels = ["B-PER", "I-PER", "O", "B-LOC", "I-LOC", "O"]
        records = split_chunks(labels, [0, 2, 4, 6])
        with tempfile.TemporaryDirectory() as directory:
            input_path = Path(directory) / "chunks.json"
            output_path = Path(directory) / "report.json"
            input_path.write_text(json.dumps({"chunks": records}), encoding="utf-8")
            exit_code = cli_main(
                ["eval", str(input_path), "--output", str(output_path), "--check-parity", "--audit"]
            )
            self.assertEqual(exit_code, 0)
            report = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertTrue(report["counts_match"])
            self.assertEqual(report["streaming"]["true_positives"], 2)
            self.assertEqual(len(report["audit"]), 1)

            bench_output = Path(directory) / "bench.json"
            bench_exit = cli_main(
                [
                    "bench",
                    "--tokens",
                    "20000",
                    "--chunk-size",
                    "256",
                    "--repeats",
                    "1",
                    "--output",
                    str(bench_output),
                ]
            )
            self.assertEqual(bench_exit, 0)
            bench_report = json.loads(bench_output.read_text(encoding="utf-8"))
            self.assertEqual(bench_report["tokens"], 20000)
            self.assertGreater(bench_report["median_tokens_per_second"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
