"""JSON and JSONL input loading for the command line and acceptance tools."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

from .counter import Shard, Trajectory, TransitionCounter, _shard_from_mapping, _trajectory_from_mapping

SEQUENCE_ID_FIELDS = (
    "sequence_id",
    "seq_id",
    "sequence",
    "session_id",
    "entity_id",
    "trace_id",
    "trajectory_id",
    "sequenceId",
    "seqId",
    "序列ID",
    "轨迹ID",
)
STATE_FIELDS = (
    "state",
    "state_name",
    "state_label",
    "current_state",
    "status",
    "label",
    "stateId",
    "state_id",
    "状态",
    "标签",
)
ORDER_FIELDS = ("position", "index", "step", "order", "seq_index", "sequence_index", "offset", "位置", "序号")
TIME_FIELDS = ("timestamp", "time", "ts", "event_time", "occurred_at", "时间")
SOURCE_FIELDS = ("from_state", "source_state", "source", "prev_state", "previous_state", "from", "源状态", "起始状态")
TARGET_FIELDS = ("to_state", "target_state", "target", "next_state", "to", "目标状态", "结束状态")


def read_jsonl(path: str | Path) -> list[Any]:
    rows: list[Any] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON on line {line_number}: {exc}") from exc
    return rows


def load_document(path: str | Path) -> Any:
    source = Path(path)
    text = source.read_text(encoding="utf-8")
    if source.suffix.lower() == ".jsonl":
        return read_jsonl(source)
    return json.loads(text)


def parse_text_document(text: str) -> Any:
    stripped = text.strip()
    if not stripped:
        return []
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        rows = []
        for line_number, line in enumerate(stripped.splitlines(), 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON on line {line_number}: {exc}") from exc
        return rows


def _first_field(record: MappingLike, names: tuple[str, ...]) -> Any:
    for name in names:
        if name in record and record[name] is not None:
            return record[name]
    return None


MappingLike = dict[str, Any]


def is_transition_record(record: dict[str, Any]) -> bool:
    return _first_field(record, SOURCE_FIELDS) is not None and _first_field(
        record, TARGET_FIELDS
    ) is not None


def add_observation_records(counter: TransitionCounter, records: Iterable[dict[str, Any]]) -> None:
    """Group state observations by sequence and apply deterministic ordering."""

    grouped: dict[Any, list[tuple[tuple[Any, Any, int], Any]]] = defaultdict(list)
    ungrouped: list[tuple[tuple[Any, Any, int], Any]] = []

    for original_index, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError("observation records must be JSON objects")
        if is_transition_record(record):
            counter.add_transitions([record])
            continue

        state = _first_field(record, STATE_FIELDS)
        if state is None:
            raise ValueError("observation record requires a state field")
        sequence_id = _first_field(record, SEQUENCE_ID_FIELDS)
        order = _first_field(record, ORDER_FIELDS)
        timestamp = _first_field(record, TIME_FIELDS)
        sort_key = (
            order is None,
            order if order is not None else original_index,
            timestamp is None,
            timestamp if timestamp is not None else original_index,
            original_index,
        )
        item = (sort_key, state)
        if sequence_id is None:
            ungrouped.append(item)
        else:
            grouped[sequence_id].append(item)

    if ungrouped:
        ordered = [state for _, state in sorted(ungrouped, key=lambda item: item[0])]
        counter.add_sequence(ordered)

    for sequence_records in grouped.values():
        ordered = [state for _, state in sorted(sequence_records, key=lambda item: item[0])]
        counter.add_sequence(ordered)


def add_document(counter: TransitionCounter, document: Any) -> None:
    """Add a JSON/JSONL document in any supported top-level shape."""

    if document is None:
        return
    if isinstance(document, list):
        if _is_scalar_state_sequence(document):
            counter.add_sequence(document)
            return
        for item in document:
            if isinstance(item, list):
                if _is_scalar_state_sequence(item):
                    counter.add_sequence(item)
                else:
                    add_document(counter, item)
            else:
                add_document(counter, item)
        return
    if not isinstance(document, dict):
        raise ValueError(f"unsupported input document type {type(document).__name__}")

    if "shards" in document and isinstance(document["shards"], list):
        for shard_data in document["shards"]:
            counter.add_shard(_shard_from_mapping(shard_data))
        return

    if "records" in document and isinstance(document["records"], list):
        add_observation_records(counter, document["records"])
        return

    if is_transition_record(document):
        counter.add_transitions([document])
        return

    if any(field in document for field in ("states", "sequence", "labels", "states_list")):
        counter.add_trajectory(_trajectory_from_mapping(document))
        return

    if any(field in document for field in ("sequences", "sequence_list")):
        mapping = document.get("mapping", document.get("state_map"))
        sequences = document.get("sequences", document.get("sequence_list", []))
        for sequence in sequences:
            counter.add_sequence(sequence, mapping=mapping)
        return

    # A shard object uses sequences/trajectories/transitions and optional map.
    counter.add_shard(_shard_from_mapping(document))


def count_document(document: Any, **counter_options: Any) -> tuple[TransitionCounter, Any]:
    counter = TransitionCounter(**counter_options)
    add_document(counter, document)
    return counter, counter.report()


def _is_scalar_state_sequence(document: list[Any]) -> bool:
    return all(not isinstance(item, (list, dict)) for item in document)
