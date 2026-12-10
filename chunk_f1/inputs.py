"""Flexible normalization for chunk records and entity records."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from .model import Entity


SEQUENCE_ID_KEYS = (
    "sequence_id",
    "seq_id",
    "sequence",
    "doc_id",
    "document_id",
    "sample_id",
    "record_id",
)

START_KEYS = (
    "start",
    "offset",
    "start_token",
    "token_start",
    "start_index",
    "begin",
    "begin_token",
)

GOLD_TAG_KEYS = (
    "gold_labels",
    "gold_tags",
    "gold",
    "true_labels",
    "true_tags",
    "y_true",
    "reference_labels",
    "reference",
    "target_labels",
    "labels",
)

PRED_TAG_KEYS = (
    "pred_labels",
    "pred_tags",
    "predicted_labels",
    "prediction_labels",
    "pred",
    "predictions",
    "y_pred",
    "hypothesis_labels",
    "hypothesis",
)

GOLD_ENTITY_KEYS = (
    "gold_entities",
    "gold_spans",
    "reference_entities",
    "gold_chunks",
    "true_entities",
)

PRED_ENTITY_KEYS = (
    "pred_entities",
    "pred_spans",
    "predicted_entities",
    "prediction_entities",
    "pred_chunks",
    "predictions_entities",
)

CHUNK_ID_KEYS = ("chunk_id", "chunk_index", "shard_id", "part_id")


@dataclass(slots=True)
class ChunkRecord:
    sequence_id: str
    start: int | None
    gold_tags: Sequence[Any] | None
    pred_tags: Sequence[Any] | None
    gold_entities: Sequence[Any] | None
    pred_entities: Sequence[Any] | None
    chunk_id: str | None


def _mapping_value(data: Mapping[str, Any], keys: Sequence[str]) -> Any:
    for key in keys:
        if key in data and data[key] is not None:
            return data[key]
    return None


def _attribute_value(obj: Any, keys: Sequence[str]) -> Any:
    for key in keys:
        if hasattr(obj, key):
            value = getattr(obj, key)
            if value is not None:
                return value
    return None


def _record_value(record: Any, keys: Sequence[str]) -> Any:
    if isinstance(record, Mapping):
        return _mapping_value(record, keys)
    return _attribute_value(record, keys)


def coerce_chunk(record: Any, *, default_sequence_id: str = "default") -> ChunkRecord:
    """Normalize the many common chunk dictionary/tuple shapes."""

    if isinstance(record, ChunkRecord):
        return record

    if isinstance(record, Entity):
        # A single entity is treated as an entity-only gold or prediction?
        # Callers should use add_entities for a pair; this keeps accidental
        # Entity input explicit rather than silently treating it as tags.
        raise TypeError("an Entity is not a paired chunk; use add_entities")

    if isinstance(record, Mapping) or hasattr(record, "sequence_id") or hasattr(record, "gold_labels"):
        sequence_id = _record_value(record, SEQUENCE_ID_KEYS)
        if sequence_id is None:
            sequence_id = default_sequence_id
        start = _record_value(record, START_KEYS)
        chunk_id = _record_value(record, CHUNK_ID_KEYS)
        gold_tags = _record_value(record, GOLD_TAG_KEYS)
        pred_tags = _record_value(record, PRED_TAG_KEYS)
        gold_entities = _record_value(record, GOLD_ENTITY_KEYS)
        pred_entities = _record_value(record, PRED_ENTITY_KEYS)

        if gold_tags is None and pred_tags is None and gold_entities is None and pred_entities is None:
            raise ValueError(f"chunk contains no gold/pred labels or entities: {record!r}")
        return ChunkRecord(
            sequence_id=str(sequence_id),
            start=None if start is None else int(start),
            gold_tags=gold_tags,
            pred_tags=pred_tags,
            gold_entities=gold_entities,
            pred_entities=pred_entities,
            chunk_id=None if chunk_id is None else str(chunk_id),
        )

    if isinstance(record, Sequence) and not isinstance(record, (str, bytes)):
        values = list(record)
        if len(values) == 2:
            gold, pred = values
            return ChunkRecord(default_sequence_id, None, gold, pred, None, None, None)
        if len(values) == 3:
            first, gold, pred = values
            if isinstance(first, int):
                return ChunkRecord(default_sequence_id, first, gold, pred, None, None, None)
            return ChunkRecord(str(first), None, gold, pred, None, None, None)
        if len(values) == 4:
            first, second, gold, pred = values
            if isinstance(second, int):
                return ChunkRecord(str(first), second, gold, pred, None, None, None)
            return ChunkRecord(str(first), None, second, gold, None, None, None)
        raise ValueError(f"unsupported positional chunk shape with {len(values)} fields")

    raise TypeError(f"unsupported chunk record: {type(record).__name__}")


def coerce_entities(values: Sequence[Any], default_sequence_id: str) -> list[Entity]:
    return [Entity.from_value(value, default_sequence_id) for value in values]


def tags_length(tags: Sequence[Any] | None) -> int:
    return 0 if tags is None else len(tags)
