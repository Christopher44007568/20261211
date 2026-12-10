"""Independent full-sequence reference and itemized entity audit."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from .inputs import ChunkRecord, coerce_chunk, coerce_entities
from .model import Entity, F1Report, MetricCounts
from .tags import TagScheme, parse_tags


@dataclass(frozen=True, slots=True)
class TypeMismatch:
    sequence_id: str
    start: int
    end: int
    gold_labels: tuple[str, ...]
    predicted_labels: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "sequence_id": self.sequence_id,
            "start": self.start,
            "end": self.end,
            "gold_labels": list(self.gold_labels),
            "predicted_labels": list(self.predicted_labels),
        }


@dataclass(slots=True)
class EntityAudit:
    matched: list[Entity] = field(default_factory=list)
    missing: list[Entity] = field(default_factory=list)
    spurious: list[Entity] = field(default_factory=list)
    type_mismatches: list[TypeMismatch] = field(default_factory=list)
    duplicate_gold_keys: int = 0
    duplicate_predicted_keys: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "matched": [entity.to_dict() for entity in self.matched],
            "missing": [entity.to_dict() for entity in self.missing],
            "spurious": [entity.to_dict() for entity in self.spurious],
            "type_mismatches": [item.to_dict() for item in self.type_mismatches],
            "duplicate_gold_keys": self.duplicate_gold_keys,
            "duplicate_predicted_keys": self.duplicate_predicted_keys,
            "counts": {
                "matched": len(self.matched),
                "missing": len(self.missing),
                "spurious": len(self.spurious),
                "type_mismatches": len(self.type_mismatches),
            },
        }


def canonical_entity_map(entities: Sequence[Entity]) -> tuple[dict[tuple[str, int, int, str], Entity], int]:
    unique: dict[tuple[str, int, int, str], Entity] = {}
    duplicates = 0
    for entity in entities:
        key = entity.key
        if key in unique:
            duplicates += 1
        else:
            unique[key] = entity
    return unique, duplicates


def audit_entity_lists(
    gold_entities: Sequence[Entity],
    predicted_entities: Sequence[Entity],
) -> EntityAudit:
    gold_map, gold_duplicates = canonical_entity_map(gold_entities)
    pred_map, pred_duplicates = canonical_entity_map(predicted_entities)
    matched_keys = set(gold_map) & set(pred_map)

    audit = EntityAudit(
        matched=[gold_map[key] for key in sorted(matched_keys)],
        missing=[gold_map[key] for key in sorted(set(gold_map) - set(pred_map))],
        spurious=[pred_map[key] for key in sorted(set(pred_map) - set(gold_map))],
        duplicate_gold_keys=gold_duplicates,
        duplicate_predicted_keys=pred_duplicates,
    )

    gold_spans: dict[tuple[str, int, int], list[str]] = {}
    pred_spans: dict[tuple[str, int, int], list[str]] = {}
    for entity in gold_map.values():
        gold_spans.setdefault(entity.span_key, []).append(entity.label)
    for entity in pred_map.values():
        pred_spans.setdefault(entity.span_key, []).append(entity.label)

    for span_key in sorted(set(gold_spans) & set(pred_spans)):
        gold_labels = tuple(sorted(gold_spans[span_key]))
        pred_labels = tuple(sorted(pred_spans[span_key]))
        if gold_labels != pred_labels:
            audit.type_mismatches.append(
                TypeMismatch(span_key[0], span_key[1], span_key[2], gold_labels, pred_labels)
            )
    return audit


def _coerce_tag_values(value: Any) -> Sequence[Any] | None:
    if value is None:
        return None
    if isinstance(value, (str, bytes)):
        return None
    if isinstance(value, Sequence):
        return value
    return None


def _coerce_entity_values(value: Any, sequence_id: str) -> list[Entity] | None:
    if value is None:
        return None
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return coerce_entities(value, sequence_id)
    if isinstance(value, Entity):
        return [value]
    return None


def evaluate_entity_lists(
    gold_entities: Sequence[Entity | Mapping[str, Any] | Sequence[Any]],
    predicted_entities: Sequence[Entity | Mapping[str, Any] | Sequence[Any]],
    *,
    zero_division: float = 0.0,
) -> F1Report:
    gold = coerce_entities(gold_entities, "default")
    predicted = coerce_entities(predicted_entities, "default")
    return _report_from_entities(gold, predicted, tokens=0, sequences=1, zero_division=zero_division)


evaluate_entities = evaluate_entity_lists


def _report_from_entities(
    gold: Sequence[Entity],
    predicted: Sequence[Entity],
    *,
    tokens: int,
    sequences: int,
    zero_division: float,
) -> F1Report:
    gold_map, _ = canonical_entity_map(gold)
    pred_map, _ = canonical_entity_map(predicted)
    matches = set(gold_map) & set(pred_map)
    counts = MetricCounts()
    counts.add_entity_counts(
        list(gold_map.values()),
        list(pred_map.values()),
        matches,
        tokens=tokens,
        sequences=sequences,
    )
    return counts.build_report(zero_division=zero_division)


def evaluate_sequence(
    gold: Any = None,
    predicted: Any = None,
    *,
    sequence_id: str = "default",
    gold_labels: Sequence[Any] | None = None,
    pred_labels: Sequence[Any] | None = None,
    gold_entities: Sequence[Any] | None = None,
    pred_entities: Sequence[Any] | None = None,
    scheme: str | TagScheme = TagScheme.AUTO,
    zero_division: float = 0.0,
    audit: bool = False,
) -> F1Report | tuple[F1Report, EntityAudit]:
    """Evaluate one complete sequence.

    Label lists are the primary input.  Entity lists may also be supplied
    directly.  When ``audit=True``, return ``(report, audit)``.
    """

    gold_tags = gold_labels if gold_labels is not None else _coerce_tag_values(gold)
    pred_tags = pred_labels if pred_labels is not None else _coerce_tag_values(predicted)

    if gold_entities is None and gold_tags is None:
        gold_entities = _coerce_entity_values(gold, sequence_id)
    if pred_entities is None and pred_tags is None:
        pred_entities = _coerce_entity_values(predicted, sequence_id)

    if gold_tags is not None and pred_tags is not None:
        if len(gold_tags) != len(pred_tags):
            raise ValueError(
                f"gold and pred label lengths differ for sequence {sequence_id!r}: "
                f"{len(gold_tags)} != {len(pred_tags)}"
            )
        gold_entity_list = parse_tags(sequence_id, gold_tags, scheme=scheme)
        pred_entity_list = parse_tags(sequence_id, pred_tags, scheme=scheme)
        tokens = len(gold_tags)
    elif gold_entities is not None and pred_entities is not None:
        gold_entity_list = coerce_entities(gold_entities, sequence_id)
        pred_entity_list = coerce_entities(pred_entities, sequence_id)
        tokens = 0
    else:
        raise ValueError("provide paired gold/pred labels or paired gold/pred entities")

    report = _report_from_entities(
        gold_entity_list,
        pred_entity_list,
        tokens=tokens,
        sequences=1,
        zero_division=zero_division,
    )
    if audit:
        return report, audit_entity_lists(gold_entity_list, pred_entity_list)
    return report


def evaluate_sequences(
    sequences: Mapping[str, tuple[Sequence[Any], Sequence[Any]]] | Sequence[Mapping[str, Any]],
    *,
    scheme: str | TagScheme = TagScheme.AUTO,
    zero_division: float = 0.0,
    audit: bool = False,
) -> F1Report | tuple[F1Report, list[EntityAudit]]:
    """Evaluate many complete sequences and return micro-averaged counts."""

    counts = MetricCounts()
    audits: list[EntityAudit] = []

    if isinstance(sequences, Mapping):
        items = [(str(sequence_id), value) for sequence_id, value in sequences.items()]
    else:
        items = []
        for index, item in enumerate(sequences):
            if isinstance(item, Mapping):
                record = coerce_chunk(item, default_sequence_id=f"sequence-{index}")
                items.append((record.sequence_id, record))
            else:
                items.append((f"sequence-{index}", item))

    for sequence_id, value in items:
        if isinstance(value, ChunkRecord):
            gold_tags, pred_tags = value.gold_tags, value.pred_tags
            gold_entities, pred_entities = value.gold_entities, value.pred_entities
        elif isinstance(value, tuple) and len(value) == 2:
            gold_tags, pred_tags = value
            gold_entities = pred_entities = None
        else:
            raise TypeError(f"unsupported sequence specification: {value!r}")

        if gold_tags is not None and pred_tags is not None:
            if len(gold_tags) != len(pred_tags):
                raise ValueError(f"label length mismatch in sequence {sequence_id!r}")
            gold_entity_list = parse_tags(sequence_id, gold_tags, scheme=scheme)
            pred_entity_list = parse_tags(sequence_id, pred_tags, scheme=scheme)
            tokens = len(gold_tags)
        else:
            gold_entity_list = coerce_entities(gold_entities or [], sequence_id)
            pred_entity_list = coerce_entities(pred_entities or [], sequence_id)
            tokens = 0

        gold_map, gold_duplicates = canonical_entity_map(gold_entity_list)
        pred_map, pred_duplicates = canonical_entity_map(pred_entity_list)
        matches = set(gold_map) & set(pred_map)
        counts.add_entity_counts(
            list(gold_map.values()),
            list(pred_map.values()),
            matches,
            tokens=tokens,
            sequences=1,
        )
        if audit:
            item_audit = audit_entity_lists(gold_entity_list, pred_entity_list)
            item_audit.duplicate_gold_keys += gold_duplicates
            item_audit.duplicate_predicted_keys += pred_duplicates
            audits.append(item_audit)

    report = counts.build_report(zero_division=zero_division)
    if audit:
        return report, audits
    return report


def _assemble_tag_side(records: Sequence[ChunkRecord], side: str) -> list[Any]:
    positioned: list[tuple[int, Any]] = []
    has_offsets = False
    for record in records:
        tags = record.gold_tags if side == "gold" else record.pred_tags
        if tags is None:
            continue
        if record.start is not None:
            has_offsets = True
            for index, tag in enumerate(tags):
                positioned.append((record.start + index, tag))
        else:
            # Preserve chunk arrival order for offset-less streaming inputs.
            base = len(positioned)
            for index, tag in enumerate(tags):
                positioned.append((base + index, tag))

    if not has_offsets:
        return [tag for _, tag in positioned]

    if not positioned:
        return []
    length = max(position for position, _ in positioned) + 1
    assembled: list[Any] = [None] * length
    for position, tag in positioned:
        previous = assembled[position]
        if previous is not None and previous != tag:
            raise ValueError(
                f"conflicting duplicate {side} label at global token {position}: {previous!r} != {tag!r}"
            )
        assembled[position] = tag
    return assembled


def evaluate_chunks(
    chunks: Sequence[Any],
    *,
    scheme: str | TagScheme = TagScheme.AUTO,
    zero_division: float = 0.0,
    audit: bool = False,
) -> F1Report | tuple[F1Report, list[EntityAudit]]:
    """Reassemble chunk records into complete sequences and score exactly."""

    records = [coerce_chunk(chunk) for chunk in chunks]
    grouped: dict[str, list[ChunkRecord]] = {}
    for record in records:
        grouped.setdefault(record.sequence_id, []).append(record)

    sequence_specs: dict[str, tuple[Sequence[Any], Sequence[Any]]] = {}
    entity_audits: list[EntityAudit] = []
    counts = MetricCounts()

    for sequence_id, group in grouped.items():
        tag_records = [
            record
            for record in group
            if record.gold_tags is not None or record.pred_tags is not None
        ]
        entity_records = [
            record
            for record in group
            if record.gold_entities is not None or record.pred_entities is not None
        ]

        if tag_records:
            gold_tags = _assemble_tag_side(tag_records, "gold")
            pred_tags = _assemble_tag_side(tag_records, "pred")
            if len(gold_tags) != len(pred_tags):
                raise ValueError(
                    f"reassembled label length mismatch for {sequence_id!r}: "
                    f"{len(gold_tags)} != {len(pred_tags)}"
                )
            gold_entities = parse_tags(sequence_id, gold_tags, scheme=scheme)
            pred_entities = parse_tags(sequence_id, pred_tags, scheme=scheme)
            tokens = len(gold_tags)
        else:
            gold_values: list[Any] = []
            pred_values: list[Any] = []
            for record in entity_records:
                if record.gold_entities is not None:
                    gold_values.extend(record.gold_entities)
                if record.pred_entities is not None:
                    pred_values.extend(record.pred_entities)
            gold_entities = coerce_entities(gold_values, sequence_id)
            pred_entities = coerce_entities(pred_values, sequence_id)
            tokens = 0

        gold_map, gold_duplicates = canonical_entity_map(gold_entities)
        pred_map, pred_duplicates = canonical_entity_map(pred_entities)
        matches = set(gold_map) & set(pred_map)
        counts.add_entity_counts(
            list(gold_map.values()),
            list(pred_map.values()),
            matches,
            tokens=tokens,
            sequences=1,
        )
        if audit:
            item_audit = audit_entity_lists(gold_entities, pred_entities)
            item_audit.duplicate_gold_keys += gold_duplicates
            item_audit.duplicate_predicted_keys += pred_duplicates
            entity_audits.append(item_audit)

    report = counts.build_report(zero_division=zero_division)
    if audit:
        return report, entity_audits
    return report
