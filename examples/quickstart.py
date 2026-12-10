"""Minimal end-to-end example for the chunk F1 aggregator."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chunk_f1 import ChunkF1Aggregator, evaluate_sequence

gold = [
    "B-PER", "I-PER", "I-PER", "O",
    "B-ORG", "I-ORG", "O",
    "B-LOC", "I-LOC", "I-LOC", "O",
]
pred = gold[:]
pred[7:10] = ["B-ORG", "I-ORG", "I-ORG"]  # Same span, wrong type: not a hit.

chunks = [
    (0, 2),
    (2, 6),
    (6, len(gold)),
]

aggregator = ChunkF1Aggregator()
for start, end in chunks:
    aggregator.add(
        gold[start:end],
        pred[start:end],
        sequence_id="news-001",
        start=start,
    )

report = aggregator.finish()
reference = evaluate_sequence(gold, pred, sequence_id="news-001")

print("streaming counts:", report.gold_entities, report.predicted_entities, report.true_positives)
print(f"precision={report.precision:.4f} recall={report.recall:.4f} f1={report.f1:.4f}")
print("reference f1:", f"{reference.f1:.4f}")
print("by label:", {label: metric.f1 for label, metric in report.by_label.items()})
