"""Core data structures and metric arithmetic."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence


@dataclass(frozen=True, slots=True)
class Entity:
    """A canonical entity in one sequence.

    Spans are half-open token offsets in the original, unchunked sequence.
    The identity deliberately contains the label because an entity with the
    same span but a different type is a type error, not a true positive.
    """

    sequence_id: str
    start: int
    end: int
    label: str

    @property
    def type(self) -> str:
        return self.label

    @property
    def key(self) -> tuple[str, int, int, str]:
        return (self.sequence_id, self.start, self.end, self.label)

    @property
    def span_key(self) -> tuple[str, int, int]:
        return (self.sequence_id, self.start, self.end)

    def to_dict(self) -> dict[str, Any]:
        return {
            "sequence_id": self.sequence_id,
            "start": self.start,
            "end": self.end,
            "label": self.label,
            "type": self.label,
        }

    @classmethod
    def from_value(cls, value: Any, default_sequence_id: str = "default") -> "Entity":
        if isinstance(value, Entity):
            return value
        if isinstance(value, Mapping):
            data = value
            sequence_id = str(
                data.get("sequence_id")
                or data.get("seq_id")
                or data.get("doc_id")
                or data.get("document_id")
                or default_sequence_id
            )
            start = _first_number(data, ("start", "start_token", "token_start", "begin", "begin_token", "start_index"))
            end = _first_number(data, ("end", "end_token", "token_end", "finish", "end_index"))
            label = _first_string(data, ("label", "type", "entity_type", "tag", "entity_label"))
            span = data.get("span") or data.get("position")
            if (start is None or end is None) and isinstance(span, Sequence) and len(span) >= 2:
                start = int(span[0])
                end = int(span[1])
            if start is None or end is None:
                raise ValueError(f"entity is missing a span: {value!r}")
            if label is None:
                raise ValueError(f"entity is missing a label: {value!r}")
            return cls(sequence_id, int(start), int(end), str(label))
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            if len(value) == 4:
                sequence_id, start, end, label = value
                return cls(str(sequence_id), int(start), int(end), str(label))
            if len(value) == 3:
                start, end, label = value
                return cls(default_sequence_id, int(start), int(end), str(label))
        raise TypeError(f"unsupported entity representation: {value!r}")


def _first_number(data: Mapping[str, Any], keys: Sequence[str]) -> int | float | None:
    for key in keys:
        if key in data and data[key] is not None:
            return data[key]
    return None


def _first_string(data: Mapping[str, Any], keys: Sequence[str]) -> str | None:
    for key in keys:
        if key in data and data[key] is not None:
            return str(data[key])
    return None


def ratio(numerator: int, denominator: int, empty_value: float = 0.0) -> float:
    """Return ``numerator / denominator`` with an explicit zero-denominator rule."""

    if denominator == 0:
        return empty_value if numerator == 0 else 0.0
    return numerator / denominator


def f1_score(tp: int, gold: int, predicted: int, zero_division: float = 0.0) -> float:
    precision = ratio(tp, predicted, zero_division)
    recall = ratio(tp, gold, zero_division)
    if precision + recall == 0.0:
        return zero_division
    return 2.0 * precision * recall / (precision + recall)


@dataclass(frozen=True, slots=True)
class LabelMetric:
    label: str
    gold: int
    predicted: int
    true_positives: int
    precision: float
    recall: float
    f1: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "gold": self.gold,
            "predicted": self.predicted,
            "true_positives": self.true_positives,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
        }


@dataclass(slots=True)
class MetricCounts:
    """Mutable aggregate counts used by the streaming implementation."""

    sequences: int = 0
    tokens: int = 0
    gold_entities: int = 0
    predicted_entities: int = 0
    true_positives: int = 0
    gold_by_label: dict[str, int] = field(default_factory=dict)
    predicted_by_label: dict[str, int] = field(default_factory=dict)
    tp_by_label: dict[str, int] = field(default_factory=dict)

    def add_entity_counts(
        self,
        gold: Iterable[Entity],
        predicted: Iterable[Entity],
        matches: set[tuple[str, int, int, str]],
        tokens: int = 0,
        sequences: int = 0,
    ) -> None:
        gold_unique = {entity.key: entity.label for entity in gold}
        predicted_unique = {entity.key: entity.label for entity in predicted}
        self.sequences += sequences
        self.tokens += tokens
        self.gold_entities += len(gold_unique)
        self.predicted_entities += len(predicted_unique)
        self.true_positives += len(matches)
        for label in gold_unique.values():
            self.gold_by_label[label] = self.gold_by_label.get(label, 0) + 1
        for label in predicted_unique.values():
            self.predicted_by_label[label] = self.predicted_by_label.get(label, 0) + 1
        for key in matches:
            label = key[3]
            self.tp_by_label[label] = self.tp_by_label.get(label, 0) + 1

    def build_report(self, zero_division: float = 0.0) -> "F1Report":
        labels = sorted(set(self.gold_by_label) | set(self.predicted_by_label) | set(self.tp_by_label))
        by_label: dict[str, LabelMetric] = {}
        for label in labels:
            gold = self.gold_by_label.get(label, 0)
            predicted = self.predicted_by_label.get(label, 0)
            tp = self.tp_by_label.get(label, 0)
            precision = ratio(tp, predicted, zero_division)
            recall = ratio(tp, gold, zero_division)
            by_label[label] = LabelMetric(
                label=label,
                gold=gold,
                predicted=predicted,
                true_positives=tp,
                precision=precision,
                recall=recall,
                f1=f1_score(tp, gold, predicted, zero_division),
            )
        return F1Report(
            sequences=self.sequences,
            tokens=self.tokens,
            gold_entities=self.gold_entities,
            predicted_entities=self.predicted_entities,
            true_positives=self.true_positives,
            precision=ratio(self.true_positives, self.predicted_entities, zero_division),
            recall=ratio(self.true_positives, self.gold_entities, zero_division),
            f1=f1_score(
                self.true_positives,
                self.gold_entities,
                self.predicted_entities,
                zero_division,
            ),
            by_label=by_label,
        )


@dataclass(frozen=True, slots=True)
class F1Report:
    sequences: int
    tokens: int
    gold_entities: int
    predicted_entities: int
    true_positives: int
    precision: float
    recall: float
    f1: float
    by_label: dict[str, LabelMetric]

    @property
    def false_positives(self) -> int:
        return self.predicted_entities - self.true_positives

    @property
    def false_negatives(self) -> int:
        return self.gold_entities - self.true_positives

    def to_dict(self) -> dict[str, Any]:
        return {
            "sequences": self.sequences,
            "tokens": self.tokens,
            "gold_entities": self.gold_entities,
            "predicted_entities": self.predicted_entities,
            "true_positives": self.true_positives,
            "false_positives": self.false_positives,
            "false_negatives": self.false_negatives,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "by_label": {label: metric.to_dict() for label, metric in sorted(self.by_label.items())},
        }
