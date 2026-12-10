"""Streaming chunk F1 aggregator with frontier-only cross-boundary state."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

from .inputs import ChunkRecord, coerce_chunk, coerce_entities
from .model import Entity, F1Report, MetricCounts
from .reference import EntityAudit, audit_entity_lists, canonical_entity_map
from .tags import TagScheme, TagStreamParser


@dataclass(slots=True)
class _SequenceFrontier:
    sequence_id: str
    gold_parser: TagStreamParser
    pred_parser: TagStreamParser
    next_offset: int = 0
    chunks: int = 0

    @property
    def boundary_entities(self) -> int:
        return self.gold_parser.active_entity_count + self.pred_parser.active_entity_count


class ChunkF1Aggregator:
    """Aggregate paired gold/pred label chunks as if scored on full sequences.

    Chunks for one ``sequence_id`` must arrive in token order.  Global spans
    come from explicit ``start``/``offset`` when present; otherwise offsets
    are derived from the cumulative label lengths.  Different sequence IDs
    may be interleaved.

    Completed entities are scored in the chunk where their span becomes
    complete.  An entity crossing a chunk boundary remains in the parser
    frontier and is emitted exactly once by the chunk containing its end.
    """

    def __init__(
        self,
        *,
        scheme: str | TagScheme = TagScheme.AUTO,
        zero_division: float = 0.0,
        record_audit: bool = False,
        deduplicate_chunk_ids: bool = False,
    ) -> None:
        self.scheme = scheme if isinstance(scheme, TagScheme) else TagScheme(str(scheme).lower())
        self.zero_division = zero_division
        self.record_audit = record_audit
        self.deduplicate_chunk_ids = deduplicate_chunk_ids
        self.counts = MetricCounts()
        self._frontiers: dict[str, _SequenceFrontier] = {}
        self._seen_chunk_ids: set[tuple[str, str]] = set()
        self._audits: list[EntityAudit] = [] if record_audit else None
        self.chunks_processed = 0
        self.finished = False

    def add_chunk(self, chunk: Any) -> "ChunkF1Aggregator":
        record = coerce_chunk(chunk)
        return self._add_record(record)

    def add(
        self,
        gold_labels: Any = None,
        pred_labels: Sequence[Any] | None = None,
        *,
        sequence_id: str = "default",
        start: int | None = None,
        chunk_id: str | None = None,
        chunk: Any = None,
    ) -> "ChunkF1Aggregator":
        if chunk is not None:
            return self.add_chunk(chunk)
        if pred_labels is None:
            if isinstance(gold_labels, (Mapping, ChunkRecord)):
                return self.add_chunk(gold_labels)
            if isinstance(gold_labels, Sequence) and not isinstance(gold_labels, (str, bytes)) and len(gold_labels) == 2:
                gold_labels, pred_labels = gold_labels
            else:
                raise TypeError("add requires paired gold/pred label sequences or one chunk record")
        return self._add_paired(
            sequence_id=sequence_id,
            start=start,
            chunk_id=chunk_id,
            gold_tags=gold_labels,
            pred_tags=pred_labels,
        )

    def update(self, chunk: Any) -> "ChunkF1Aggregator":
        """Alias for :meth:`add_chunk`."""

        return self.add_chunk(chunk)

    def add_labels(
        self,
        gold_labels: Sequence[Any],
        pred_labels: Sequence[Any],
        *,
        sequence_id: str = "default",
        start: int | None = None,
        chunk_id: str | None = None,
    ) -> "ChunkF1Aggregator":
        return self.add(gold_labels, pred_labels, sequence_id=sequence_id, start=start, chunk_id=chunk_id)

    def add_entities(
        self,
        gold_entities: Sequence[Any],
        pred_entities: Sequence[Any],
        *,
        sequence_id: str = "default",
    ) -> "ChunkF1Aggregator":
        gold = coerce_entities(gold_entities, sequence_id)
        predicted = coerce_entities(pred_entities, sequence_id)
        self._score_entity_group(sequence_id, gold, predicted, token_count=0)
        self.chunks_processed += 1
        return self

    def add_sequence(
        self,
        sequence_id: str,
        gold_labels: Sequence[Any],
        pred_labels: Sequence[Any],
        *,
        start: int = 0,
    ) -> F1Report:
        self.add(gold_labels, pred_labels, sequence_id=sequence_id, start=start)
        return self.finish_sequence(sequence_id)

    def _add_record(self, record: ChunkRecord) -> "ChunkF1Aggregator":
        if record.gold_tags is not None and record.pred_tags is not None:
            return self._add_paired(
                sequence_id=record.sequence_id,
                start=record.start,
                chunk_id=record.chunk_id,
                gold_tags=record.gold_tags,
                pred_tags=record.pred_tags,
            )

        gold_entities = coerce_entities(record.gold_entities or [], record.sequence_id)
        pred_entities = coerce_entities(record.pred_entities or [], record.sequence_id)
        self._score_entity_group(record.sequence_id, gold_entities, pred_entities, token_count=0)
        return self

    def _add_paired(
        self,
        *,
        sequence_id: str,
        start: int | None,
        chunk_id: str | None,
        gold_tags: Sequence[Any],
        pred_tags: Sequence[Any],
        frontier: _SequenceFrontier | None = None,
    ) -> "ChunkF1Aggregator":
        if self.deduplicate_chunk_ids and chunk_id is not None:
            identity = (sequence_id, chunk_id)
            if identity in self._seen_chunk_ids:
                return self
            self._seen_chunk_ids.add(identity)

        if frontier is None:
            frontier = self._frontiers.get(sequence_id)
        if frontier is None:
            frontier = _SequenceFrontier(
                sequence_id=sequence_id,
                gold_parser=TagStreamParser(sequence_id, self.scheme),
                pred_parser=TagStreamParser(sequence_id, self.scheme),
            )
            self._frontiers[sequence_id] = frontier
            self.counts.sequences += 1

        frontier.chunks += 1
        self.chunks_processed += 1

        if len(gold_tags) != len(pred_tags):
            raise ValueError(
                "gold/pred chunk label length mismatch for sequence "
                f"{sequence_id!r}, chunk {chunk_id!r}: "
                f"{len(gold_tags)} != {len(pred_tags)}"
            )

        offset = start if start is not None else frontier.next_offset
        gold_closed = frontier.gold_parser.feed(gold_tags, offset=offset)
        pred_closed = frontier.pred_parser.feed(pred_tags, offset=offset)
        self.counts.tokens += len(gold_tags)
        if gold_closed or pred_closed:
            self._score_entity_group(sequence_id, gold_closed, pred_closed, token_count=0)
        frontier.next_offset = offset + len(gold_tags)
        return self

    def _score_entity_group(
        self,
        sequence_id: str,
        gold_entities: Sequence[Entity],
        pred_entities: Sequence[Entity],
        *,
        token_count: int,
    ) -> None:
        gold_map, gold_duplicates = canonical_entity_map(gold_entities)
        pred_map, pred_duplicates = canonical_entity_map(pred_entities)
        matches = set(gold_map) & set(pred_map)
        self.counts.add_entity_counts(
            list(gold_map.values()),
            list(pred_map.values()),
            matches,
            tokens=token_count,
            sequences=0,
        )
        if self._audits is not None:
            audit = audit_entity_lists(gold_entities, pred_entities)
            audit.duplicate_gold_keys += gold_duplicates
            audit.duplicate_predicted_keys += pred_duplicates
            self._audits.append(audit)

    def finish_sequence(self, sequence_id: str) -> F1Report:
        frontier = self._frontiers.pop(sequence_id, None)
        if frontier is not None:
            gold_final = frontier.gold_parser.finish()
            pred_final = frontier.pred_parser.finish()
            self._score_entity_group(sequence_id, gold_final, pred_final, token_count=0)
        return self.report()

    def finish(self) -> F1Report:
        for sequence_id in list(self._frontiers):
            self.finish_sequence(sequence_id)
        self.finished = True
        return self.report()

    def compute(self) -> F1Report:
        return self.finish()

    def result(self) -> F1Report:
        return self.finish()

    def score(self) -> F1Report:
        return self.finish()

    def report(self) -> F1Report:
        return self.counts.build_report(self.zero_division)

    def metrics(self) -> F1Report:
        """Return counts for entities already closed without flushing frontiers."""

        return self.report()

    def audits(self) -> list[EntityAudit]:
        if self._audits is None:
            raise RuntimeError("audit recording was not enabled; construct with record_audit=True")
        return list(self._audits)

    def state_snapshot(self) -> dict[str, int]:
        gold_open = sum(frontier.gold_parser.active_entity_count for frontier in self._frontiers.values())
        pred_open = sum(frontier.pred_parser.active_entity_count for frontier in self._frontiers.values())
        return {
            "unfinished_sequences": len(self._frontiers),
            "open_gold_entities": gold_open,
            "open_predicted_entities": pred_open,
            "boundary_entities": gold_open + pred_open,
            "parser_frontier_slots": 2 * len(self._frontiers),
            "chunks_processed": self.chunks_processed,
            "processed_chunk_ids": len(self._seen_chunk_ids),
        }

    def __enter__(self) -> "ChunkF1Aggregator":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> bool:
        if exc_type is None:
            self.finish()
        return False


# A descriptive alias for callers that prefer the stream-oriented name.
ChunkF1Stream = ChunkF1Aggregator


def aggregate_chunks(
    chunks: Iterable[Any],
    *,
    scheme: str | TagScheme = TagScheme.AUTO,
    zero_division: float = 0.0,
    finish: bool = True,
) -> F1Report:
    """Feed all chunks through :class:`ChunkF1Aggregator` and return the report."""

    aggregator = ChunkF1Aggregator(scheme=scheme, zero_division=zero_division)
    for chunk in chunks:
        aggregator.add_chunk(chunk)
    if finish:
        return aggregator.finish()
    return aggregator.report()


chunk_f1 = aggregate_chunks
