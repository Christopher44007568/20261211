"""Zero-dependency chunk-level entity F1 aggregation.

The package implements exact entity-level precision, recall and F1 for token
label sequences that arrive as chunks.  Entities use half-open global token
spans ``[start, end)`` and are identified by
``(sequence_id, start, end, label)``.
"""

from __future__ import annotations

from .aggregator import ChunkF1Aggregator, ChunkF1Stream, aggregate_chunks, chunk_f1
from .model import Entity, F1Report, LabelMetric, MetricCounts
from .reference import (
    evaluate_chunks,
    evaluate_entities,
    evaluate_entity_lists,
    evaluate_sequence,
)
from .tags import TagScheme, parse_tags

__version__ = "1.0.0"

__all__ = [
    "ChunkF1Aggregator",
    "ChunkF1Stream",
    "Entity",
    "F1Report",
    "LabelMetric",
    "MetricCounts",
    "TagScheme",
    "aggregate_chunks",
    "chunk_f1",
    "evaluate_chunks",
    "evaluate_entities",
    "evaluate_entity_lists",
    "evaluate_sequence",
    "parse_tags",
    "__version__",
]
