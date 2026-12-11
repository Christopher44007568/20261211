"""Streaming multi-state transition counter.

The hot state is a sparse integer edge dictionary keyed by packed canonical
state ids. No Cartesian state matrix or raw sequence is retained.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .confidence import DEFAULT_CONFIDENCE_LEVEL, DEFAULT_MIN_ROW_SUPPORT
from .errors import (
    CheckpointError,
    DuplicateShardError,
    InvalidCountError,
    MissingStateError,
)
from .report import TransitionReport, build_report
from .states import (
    MISSING_POLICIES,
    apply_label_mapping,
    is_missing_value,
)

PACKED_SHIFT = 32
PACKED_MASK = (1 << PACKED_SHIFT) - 1
CHECKPOINT_FORMAT = "multistate-transition-checkpoint"
CHECKPOINT_VERSION = 1


@dataclass(frozen=True)
class Trajectory:
    """One ordered state sequence, optionally with a shard-local map."""

    states: Sequence[Any]
    trajectory_id: str | int | None = None
    mapping: Mapping[Any, Any] | None = None
    resume_from: Any = None


@dataclass(frozen=True)
class Shard:
    """An arbitrary empty or non-empty partition of transition input."""

    sequences: Sequence[Sequence[Any]] = field(default_factory=tuple)
    trajectories: Sequence[Trajectory] = field(default_factory=tuple)
    transitions: Sequence[tuple[Any, Any] | Mapping[str, Any]] = field(default_factory=tuple)
    mapping: Mapping[Any, Any] | None = None
    shard_id: str | int | None = None
    prefixes: Mapping[int | str, Any] | None = None


class TransitionCounter:
    """Count adjacent state pairs and produce a transition report."""

    def __init__(
        self,
        *,
        missing_policy: str = "break",
        missing_values: Iterable[Any] | None = None,
        missing_label: Any = None,
        confidence_level: float = DEFAULT_CONFIDENCE_LEVEL,
        min_row_support: int = DEFAULT_MIN_ROW_SUPPORT,
        track_shard_ids: bool = False,
    ) -> None:
        if missing_policy not in MISSING_POLICIES:
            raise ValueError(
                f"missing_policy must be one of {sorted(MISSING_POLICIES)}, got {missing_policy!r}"
            )
        if not 0.0 < confidence_level < 1.0:
            raise ValueError("confidence_level must be between 0 and 1")
        if min_row_support < 0:
            raise ValueError("min_row_support must be non-negative")

        self.missing_policy = missing_policy
        self.missing_values = frozenset(missing_values or ())
        self.missing_label = missing_label
        self.confidence_level = confidence_level
        self.min_row_support = min_row_support
        self.track_shard_ids = track_shard_ids

        self._labels: list[Any] = []
        self._id_by_label: dict[Any, int] = {}
        self._out_totals: list[int] = []
        self._in_totals: list[int] = []
        self._occurrences: list[int] = []
        self._edges: dict[int, int] = {}
        self._event_ids: set[Any] | None = None
        self._shard_ids: set[Any] = set()

        self.transition_count = 0
        self.observation_count = 0
        self.raw_state_count = 0
        self.missing_count = 0
        self.sequence_count = 0
        self.empty_sequence_count = 0
        self.duplicate_event_count = 0
        self.shard_count = 0

    @property
    def edges(self) -> Mapping[tuple[Any, Any], int]:
        """Sparse edge counts keyed by decoded canonical labels."""

        return _LabelEdgeView(self)

    @property
    def edge_count(self) -> int:
        return len(self._edges)

    @property
    def state_count(self) -> int:
        return len(self._labels)

    def _intern(self, label: Any) -> int:
        label_id = self._id_by_label.get(label)
        if label_id is None:
            label_id = len(self._labels)
            self._id_by_label[label] = label_id
            self._labels.append(label)
            self._out_totals.append(0)
            self._in_totals.append(0)
            self._occurrences.append(0)
        return label_id

    def _is_missing(self, value: Any) -> bool:
        return is_missing_value(value, self.missing_values)

    def _handle_missing(self, context: str) -> int | None:
        """Return a canonical state id for explicit policy, otherwise None."""

        self.missing_count += 1
        if self.missing_policy == "error":
            raise MissingStateError(
                f"missing state encountered in {context}; configure missing_policy='break' "
                "or 'explicit' to handle it"
            )
        if self.missing_policy == "explicit":
            return self._intern(self.missing_label)
        return None

    def _resolve_label(self, value: Any, mapping: Mapping[Any, Any] | None, context: str) -> int | None:
        if self._is_missing(value):
            return self._handle_missing(context)
        label = apply_label_mapping(value, mapping)
        if self._is_missing(label):
            return self._handle_missing(f"mapped state in {context}")
        return self._intern(label)

    def _add_packed_edge(self, source_id: int, target_id: int, count: int = 1) -> None:
        if not isinstance(count, int) or isinstance(count, bool) or count <= 0:
            raise InvalidCountError("edge count must be a positive integer")
        packed = (source_id << PACKED_SHIFT) | target_id
        self._edges[packed] = self._edges.get(packed, 0) + count
        self._out_totals[source_id] += count
        self._in_totals[target_id] += count
        self.transition_count += count

    def add_transition(
        self,
        source: Any,
        target: Any,
        count: int = 1,
        *,
        mapping: Mapping[Any, Any] | None = None,
        event_id: Any = None,
    ) -> int:
        """Add one direct transition edge. Returns the number counted."""

        if event_id is not None:
            if self._event_ids is None:
                self._event_ids = set()
            if event_id in self._event_ids:
                self.duplicate_event_count += 1
                return 0
            self._event_ids.add(event_id)

        source_id = self._resolve_label(source, mapping, "direct transition source")
        target_id = self._resolve_label(target, mapping, "direct transition target")
        if source_id is None or target_id is None:
            # The break policy deliberately does not invent an edge through a
            # missing endpoint or a default state.
            return 0
        self._add_packed_edge(source_id, target_id, count)
        return count

    def add_transitions(
        self,
        transitions: Iterable[tuple[Any, Any] | Mapping[str, Any]],
        *,
        mapping: Mapping[Any, Any] | None = None,
    ) -> "TransitionCounter":
        """Add many ``(source, target)`` pairs or transition dictionaries."""

        for item in transitions:
            if isinstance(item, Mapping):
                source, target, count, event_id = _parse_transition_record(item)
                self.add_transition(
                    source,
                    target,
                    count,
                    mapping=item.get("mapping", mapping),
                    event_id=event_id,
                )
            else:
                source, target = item
                self.add_transition(source, target, mapping=mapping)
        return self

    def add_sequence(
        self,
        sequence: Sequence[Any] | Iterable[Any],
        *,
        mapping: Mapping[Any, Any] | None = None,
        resume_from: Any = None,
    ) -> "TransitionCounter":
        """Count every adjacent valid pair in one ordered state sequence."""

        # Materialize once so the missing-value fallback can re-scan the same
        # items when the input is a one-shot generator.
        raw_items = list(sequence)
        if self._add_sequence_bulk(raw_items, mapping=mapping, resume_from=resume_from):
            return self
        return self._add_sequence_one_pass(raw_items, mapping=mapping, resume_from=resume_from)

    def _add_sequence_bulk(
        self,
        raw_items: list[Any],
        *,
        mapping: Mapping[Any, Any] | None,
        resume_from: Any,
    ) -> bool:
        """Fast bulk path for complete sequences without break-policy gaps.

        The common no-missing path converts labels to ids and uses the C-level
        ``Counter`` counting primitive for adjacent id pairs. If a break-policy
        missing value is found, it returns ``False`` and the one-pass path
        handles the interrupted adjacency.
        """

        ids: list[int] = []
        missing_seen = 0
        for raw_state in raw_items:
            if is_missing_value(raw_state, self.missing_values):
                if self.missing_policy == "error":
                    raise MissingStateError(
                        "missing state encountered in sequence; configure missing_policy='break' "
                        "or 'explicit' to handle it"
                    )
                if self.missing_policy == "break":
                    return False
                missing_seen += 1
                ids.append(self._intern(self.missing_label))
                continue

            label = apply_label_mapping(raw_state, mapping) if mapping is not None else raw_state
            if is_missing_value(label, self.missing_values):
                if self.missing_policy == "error":
                    raise MissingStateError(
                        "missing mapped state encountered in sequence; configure "
                        "missing_policy='break' or 'explicit' to handle it"
                    )
                if self.missing_policy == "break":
                    return False
                missing_seen += 1
                ids.append(self._intern(self.missing_label))
                continue

            ids.append(self._intern(label))

        prefix_id: int | None = None
        if resume_from is not None:
            if is_missing_value(resume_from, self.missing_values):
                if self.missing_policy == "error":
                    raise MissingStateError("missing recovery point")
                if self.missing_policy == "break":
                    return False
                missing_seen += 1
                prefix_id = self._intern(self.missing_label)
            else:
                prefix_label = apply_label_mapping(resume_from, mapping)
                if is_missing_value(prefix_label, self.missing_values):
                    if self.missing_policy == "error":
                        raise MissingStateError("missing mapped recovery point")
                    if self.missing_policy == "break":
                        return False
                    missing_seen += 1
                    prefix_id = self._intern(self.missing_label)
                else:
                    prefix_id = self._intern(prefix_label)

        self.raw_state_count += len(raw_items)
        self.missing_count += missing_seen
        self.observation_count += len(ids)
        for state_id, occurrence_count in Counter(ids).items():
            self._occurrences[state_id] += occurrence_count

        pair_counts = Counter(zip(ids, ids[1:]))
        if prefix_id is not None and ids:
            pair_counts[(prefix_id, ids[0])] += 1

        for (source_id, target_id), count in pair_counts.items():
            self._add_packed_edge(source_id, target_id, count)

        self.sequence_count += 1
        if not ids:
            self.empty_sequence_count += 1
        return True

    def _add_sequence_one_pass(
        self,
        sequence: Sequence[Any] | Iterable[Any],
        *,
        mapping: Mapping[Any, Any] | None = None,
        resume_from: Any = None,
    ) -> "TransitionCounter":
        """One-pass path used for missing-value adjacency interruption."""

        id_by_label = self._id_by_label
        labels = self._labels
        out_totals = self._out_totals
        in_totals = self._in_totals
        occurrences = self._occurrences
        edges = self._edges
        missing_values = self.missing_values
        missing_policy = self.missing_policy
        missing_label = self.missing_label
        shift = PACKED_SHIFT

        def intern(label: Any) -> int:
            label_id = id_by_label.get(label)
            if label_id is None:
                label_id = len(labels)
                id_by_label[label] = label_id
                labels.append(label)
                out_totals.append(0)
                in_totals.append(0)
                occurrences.append(0)
            return label_id

        def missing_id(context: str) -> int | None:
            self.missing_count += 1
            if missing_policy == "error":
                raise MissingStateError(
                    f"missing state encountered in {context}; configure missing_policy='break' "
                    "or 'explicit' to handle it"
                )
            if missing_policy == "explicit":
                return intern(missing_label)
            return None

        previous_id: int | None = None
        if resume_from is not None:
            if not is_missing_value(resume_from, missing_values):
                prefix_label = apply_label_mapping(resume_from, mapping)
                if not is_missing_value(prefix_label, missing_values):
                    previous_id = intern(prefix_label)
                else:
                    previous_id = missing_id("recovery point")
            else:
                previous_id = missing_id("recovery point")

        observed_in_sequence = 0
        for raw_state in sequence:
            self.raw_state_count += 1
            if is_missing_value(raw_state, missing_values):
                current_id = missing_id("sequence")
            else:
                label = apply_label_mapping(raw_state, mapping) if mapping is not None else raw_state
                if is_missing_value(label, missing_values):
                    current_id = missing_id("mapped sequence state")
                else:
                    current_id = intern(label)
            if current_id is None:
                previous_id = None
                continue

            self.observation_count += 1
            occurrences[current_id] += 1
            observed_in_sequence += 1
            if previous_id is not None:
                packed = (previous_id << shift) | current_id
                edges[packed] = edges.get(packed, 0) + 1
                out_totals[previous_id] += 1
                in_totals[current_id] += 1
                self.transition_count += 1
            previous_id = current_id

        self.sequence_count += 1
        if observed_in_sequence == 0:
            self.empty_sequence_count += 1
        return self

    def add_sequences(
        self,
        sequences: Iterable[Sequence[Any]],
        *,
        mapping: Mapping[Any, Any] | None = None,
    ) -> "TransitionCounter":
        for sequence in sequences:
            self.add_sequence(sequence, mapping=mapping)
        return self

    def add_trajectory(self, trajectory: Trajectory) -> "TransitionCounter":
        return self.add_sequence(
            trajectory.states,
            mapping=trajectory.mapping,
            resume_from=trajectory.resume_from,
        )

    def add_shard(self, shard: Shard | Mapping[str, Any]) -> "TransitionCounter":
        """Add a partition containing any supported input shapes."""

        if isinstance(shard, Mapping):
            shard = _shard_from_mapping(shard)

        if shard.shard_id is not None:
            if shard.shard_id in self._shard_ids:
                if self.track_shard_ids:
                    raise DuplicateShardError(f"duplicate shard id {shard.shard_id!r}")
                self.duplicate_event_count += 1
                return self
            self._shard_ids.add(shard.shard_id)

        self.shard_count += 1
        if shard.sequences:
            for index, sequence in enumerate(shard.sequences):
                prefix = None
                if shard.prefixes is not None:
                    prefix = shard.prefixes.get(index, shard.prefixes.get(str(index)))
                self.add_sequence(sequence, mapping=shard.mapping, resume_from=prefix)
        for trajectory in shard.trajectories:
            self.add_trajectory(trajectory)
        if shard.transitions:
            self.add_transitions(shard.transitions, mapping=shard.mapping)
        return self

    def merge(self, other: "TransitionCounter | TransitionReport | Mapping[str, Any]") -> "TransitionCounter":
        """Add all sparse edge counts from another counter or report."""

        if isinstance(other, TransitionCounter):
            for packed_edge, count in other._edges.items():
                source_id = packed_edge >> PACKED_SHIFT
                target_id = packed_edge & PACKED_MASK
                source = other._labels[source_id]
                target = other._labels[target_id]
                merged_source_id = self._intern(source)
                merged_target_id = self._intern(target)
                self._add_packed_edge(merged_source_id, merged_target_id, count)
            self.missing_count += other.missing_count
            self.observation_count += other.observation_count
            self.raw_state_count += other.raw_state_count
            self.sequence_count += other.sequence_count
            self.empty_sequence_count += other.empty_sequence_count
            self.duplicate_event_count += other.duplicate_event_count
            self.shard_count += other.shard_count
            return self

        if isinstance(other, TransitionReport):
            for edge in other.edges:
                self.add_transition(edge.source, edge.target, edge.count)
            self.missing_count += other.missing_count
            self.sequence_count += other.sequence_count
            self.empty_sequence_count += other.empty_sequence_count
            self.duplicate_event_count += other.duplicate_event_count
            self.shard_count += other.shard_count
            return self

        if isinstance(other, Mapping):
            report = _report_from_dict(other)
            return self.merge(report)
        raise TypeError(f"cannot merge {type(other).__name__}")

    def iter_edge_counts(self) -> Iterable[tuple[Any, Any, int]]:
        for packed_edge, count in self._edges.items():
            source = self._labels[packed_edge >> PACKED_SHIFT]
            target = self._labels[packed_edge & PACKED_MASK]
            yield source, target, count

    def report(self) -> TransitionReport:
        return build_report(
            labels=self._labels,
            id_by_label=self._id_by_label,
            edges=self._edges,
            out_totals=self._out_totals,
            in_totals=self._in_totals,
            transition_count=self.transition_count,
            missing_count=self.missing_count,
            sequence_count=self.sequence_count,
            empty_sequence_count=self.empty_sequence_count,
            duplicate_event_count=self.duplicate_event_count,
            shard_count=self.shard_count,
            confidence_level=self.confidence_level,
            min_row_support=self.min_row_support,
        )

    def to_checkpoint(self) -> dict[str, Any]:
        return {
            "format": CHECKPOINT_FORMAT,
            "version": CHECKPOINT_VERSION,
            "config": {
                "missing_policy": self.missing_policy,
                "missing_values": sorted(self.missing_values, key=repr),
                "missing_label": self.missing_label,
                "confidence_level": self.confidence_level,
                "min_row_support": self.min_row_support,
                "track_shard_ids": self.track_shard_ids,
            },
            "state": {
                "labels": list(self._labels),
                "edges": [
                    [
                        self._labels[packed >> PACKED_SHIFT],
                        self._labels[packed & PACKED_MASK],
                        count,
                    ]
                    for packed, count in self._edges.items()
                ],
                "event_ids": list(self._event_ids) if self._event_ids is not None else [],
                "shard_ids": list(self._shard_ids),
                "transition_count": self.transition_count,
                "observation_count": self.observation_count,
                "raw_state_count": self.raw_state_count,
                "missing_count": self.missing_count,
                "sequence_count": self.sequence_count,
                "empty_sequence_count": self.empty_sequence_count,
                "duplicate_event_count": self.duplicate_event_count,
                "shard_count": self.shard_count,
            },
        }

    def save_checkpoint(self, path: str | os.PathLike[str]) -> Path:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self.to_checkpoint(), ensure_ascii=False, indent=2, allow_nan=False)
        fd, temporary_name = tempfile.mkstemp(
            prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_name, destination)
        except BaseException as exc:
            try:
                os.unlink(temporary_name)
            except OSError:
                pass
            raise CheckpointError(f"failed to write checkpoint {destination}") from exc
        return destination

    @classmethod
    def from_checkpoint(cls, checkpoint: Mapping[str, Any] | str | os.PathLike[str]) -> "TransitionCounter":
        if isinstance(checkpoint, (str, os.PathLike)):
            try:
                payload = json.loads(Path(checkpoint).read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise CheckpointError(f"cannot read checkpoint {checkpoint}") from exc
        else:
            payload = checkpoint

        if payload.get("format") != CHECKPOINT_FORMAT or payload.get("version") != CHECKPOINT_VERSION:
            raise CheckpointError("unsupported transition checkpoint format or version")

        config = payload.get("config", {})
        state = payload.get("state", {})
        counter = cls(
            missing_policy=config.get("missing_policy", "break"),
            missing_values=config.get("missing_values", []),
            missing_label=config.get("missing_label"),
            confidence_level=config.get("confidence_level", DEFAULT_CONFIDENCE_LEVEL),
            min_row_support=config.get("min_row_support", DEFAULT_MIN_ROW_SUPPORT),
            track_shard_ids=config.get("track_shard_ids", False),
        )

        labels = list(state.get("labels", []))
        counter._labels = labels
        counter._id_by_label = {label: index for index, label in enumerate(labels)}
        counter._out_totals = [0] * len(labels)
        counter._in_totals = [0] * len(labels)
        counter._occurrences = [0] * len(labels)

        for edge in state.get("edges", []):
            source, target, count = edge
            try:
                source_id = counter._id_by_label[source]
                target_id = counter._id_by_label[target]
            except KeyError as exc:
                raise CheckpointError("checkpoint edge references an unknown state") from exc
            if not isinstance(count, int) or isinstance(count, bool) or count <= 0:
                raise CheckpointError("checkpoint edge count must be a positive integer")
            packed = (source_id << PACKED_SHIFT) | target_id
            counter._edges[packed] = counter._edges.get(packed, 0) + count
            counter._out_totals[source_id] += count
            counter._in_totals[target_id] += count
            counter.transition_count += count

        event_ids = state.get("event_ids", [])
        if event_ids:
            counter._event_ids = set(event_ids)
        counter._shard_ids = set(state.get("shard_ids", []))
        for field_name in (
            "observation_count",
            "raw_state_count",
            "missing_count",
            "sequence_count",
            "empty_sequence_count",
            "duplicate_event_count",
            "shard_count",
        ):
            setattr(counter, field_name, state.get(field_name, 0))
        return counter


class _LabelEdgeView(Mapping[tuple[Any, Any], int]):
    """Mapping view decoding packed keys into ``(source_label, target_label)``."""

    def __init__(self, counter: TransitionCounter) -> None:
        self._counter = counter

    def __getitem__(self, key: tuple[Any, Any]) -> int:
        source, target = key
        source_id = self._counter._id_by_label[source]
        target_id = self._counter._id_by_label[target]
        return self._counter._edges[(source_id << PACKED_SHIFT) | target_id]

    def __iter__(self):
        for source, target, _ in self._counter.iter_edge_counts():
            yield (source, target)

    def __len__(self) -> int:
        return len(self._counter._edges)


def _parse_transition_record(record: Mapping[str, Any]) -> tuple[Any, Any, int, Any]:
    source = _first_present(record, ("from_state", "source_state", "source", "prev_state", "previous_state", "from", "源状态", "起始状态"))
    target = _first_present(record, ("to_state", "target_state", "target", "next_state", "to", "目标状态", "结束状态"))
    if source is None or target is None:
        raise ValueError("transition record requires source and target state fields")
    count = record.get("count", record.get("weight", record.get("n", 1)))
    if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
        raise InvalidCountError("transition record count must be a positive integer")
    event_id = record.get("event_id", record.get("transition_id", record.get("id")))
    return source, target, count, event_id


def _first_present(record: Mapping[str, Any], names: tuple[str, ...]) -> Any:
    for name in names:
        if name in record and record[name] is not None:
            return record[name]
    return None


def _shard_from_mapping(data: Mapping[str, Any]) -> Shard:
    sequences = data.get("sequences", data.get("sequence_list", ()))
    trajectories_data = data.get("trajectories", ())
    trajectories = [
        item if isinstance(item, Trajectory) else _trajectory_from_mapping(item)
        for item in trajectories_data
    ]
    transitions = data.get("transitions", data.get("edges", ()))
    prefixes = data.get("prefixes")
    return Shard(
        sequences=tuple(sequences),
        trajectories=tuple(trajectories),
        transitions=tuple(transitions),
        mapping=data.get("mapping", data.get("state_map", data.get("label_map"))),
        shard_id=data.get("shard_id", data.get("id")),
        prefixes=prefixes,
    )


def _trajectory_from_mapping(data: Mapping[str, Any]) -> Trajectory:
    states = data.get("states", data.get("sequence", data.get("labels", data.get("states_list"))))
    if states is None:
        raise ValueError("trajectory requires a states or sequence field")
    return Trajectory(
        states=tuple(states),
        trajectory_id=data.get("trajectory_id", data.get("sequence_id", data.get("id"))),
        mapping=data.get("mapping", data.get("state_map")),
        resume_from=data.get("resume_from", data.get("prefix", data.get("last_state"))),
    )


def _report_from_dict(data: Mapping[str, Any]) -> TransitionReport:
    # Merge support for serialized report dictionaries. The edge list is the
    # authoritative sparse representation and is sufficient for addition.
    from .report import EdgeReport

    edges = []
    for item in data.get("edges", []):
        edges.append(
            EdgeReport(
                source=item["source"],
                target=item["target"],
                count=int(item["count"]),
                probability=item.get("probability"),
                confidence_lower=None,
                confidence_upper=None,
                confidence_center=None,
                confidence_status=item.get("confidence_status", "supported"),
            )
        )
    return TransitionReport(
        states=list(data.get("states", [])),
        edge_count=len(edges),
        transition_count=int(data.get("transition_count", sum(edge.count for edge in edges))),
        row_totals={},
        count_matrix={},
        probability_matrix={},
        edges=edges,
        missing_count=int(data.get("missing_count", 0)),
        sequence_count=int(data.get("sequence_count", 0)),
        empty_sequence_count=int(data.get("empty_sequence_count", 0)),
        duplicate_event_count=int(data.get("duplicate_event_count", 0)),
        shard_count=int(data.get("shard_count", 0)),
    )


def compute_transitions(
    sequences: Iterable[Sequence[Any]],
    *,
    mapping: Mapping[Any, Any] | None = None,
    **counter_options: Any,
) -> TransitionReport:
    """Convenience one-shot API for an iterable of ordered sequences."""

    counter = TransitionCounter(**counter_options)
    counter.add_sequences(sequences, mapping=mapping)
    return counter.report()
