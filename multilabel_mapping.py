"""Deterministic valid-label mapping for sparse multi-label supervision.

Labels use three distinct states.  ``1`` means positive, ``0`` or ``False``
means explicit negative, and ``None`` means missing.  Missing labels never
occupy a valid supervision slot, while explicit negatives remain addressable.
"""

from __future__ import annotations

import array
from dataclasses import dataclass
from typing import Iterable, Sequence, TypeAlias


Label: TypeAlias = int | bool | None
Sample: TypeAlias = tuple[int, Sequence[Label]]


@dataclass(frozen=True)
class ClassMapping:
    """One class's compact CSR slice."""

    class_id: int
    sample_ids: array.array
    targets: array.array
    valid_count: int
    positive_count: int
    negative_count: int

    @property
    def gradient_offsets(self) -> tuple[int, int]:
        return 0, self.valid_count


@dataclass(frozen=True)
class ShardGradientSegment:
    """Global valid-label positions owned by a shard for one class."""

    shard_id: int
    class_id: int
    start: int
    stop: int
    class_sample_ids: array.array
    class_targets: array.array
    positions: array.array | None = None

    @property
    def sample_ids(self) -> array.array:
        if self.positions is None:
            return self.class_sample_ids[self.start:self.stop]
        return array.array(
            "i", (self.class_sample_ids[position] for position in self.positions)
        )

    @property
    def targets(self) -> array.array:
        if self.positions is None:
            return self.class_targets[self.start:self.stop]
        return array.array(
            "b", (self.class_targets[position] for position in self.positions)
        )


@dataclass(frozen=True)
class MappedTable:
    """Deduplicated rows plus compact class and shard indexes."""

    sample_ids: tuple[int, ...]
    shard_ids: tuple[int, ...]
    class_mappings: tuple[ClassMapping, ...]
    shard_segments: tuple[ShardGradientSegment, ...]
    dropped_duplicate_count: int
    segments_by_class: dict[int, tuple[ShardGradientSegment, ...]]

    @property
    def sample_count(self) -> int:
        return len(self.sample_ids)

    @property
    def class_count(self) -> int:
        return len(self.class_mappings)

    def valid_counts(self) -> tuple[int, ...]:
        return tuple(mapping.valid_count for mapping in self.class_mappings)

    def gradient_segments_for(
        self, shard_id: int
    ) -> tuple[ShardGradientSegment, ...]:
        return tuple(
            segment for segment in self.shard_segments if segment.shard_id == shard_id
        )

    def segments_for_class(self, class_id: int) -> tuple[ShardGradientSegment, ...]:
        return self.segments_by_class.get(class_id, ())


class MultiLabelMapper:
    """One-pass builder for the fused multi-label CSR index."""

    def __init__(self, class_count: int) -> None:
        if not isinstance(class_count, int) or isinstance(class_count, bool):
            raise TypeError("class_count must be an integer")
        if class_count <= 0:
            raise ValueError("class_count must be positive")
        self.class_count = class_count

    def build(
        self,
        samples: Iterable[Sample],
        shard_ids: Sequence[int] | int | None = None,
        *,
        build_gradient_segments: bool = False,
    ) -> MappedTable:
        """Build the mapping and retain only the first occurrence of an ID."""

        if isinstance(shard_ids, int):
            static_shard = shard_ids
            shard_id_sequence = None
            need_segments_from_argument = build_gradient_segments
        elif shard_ids is None:
            static_shard = 0
            shard_id_sequence = None
            need_segments_from_argument = build_gradient_segments
        else:
            static_shard = None
            shard_id_sequence = shard_ids
            need_segments_from_argument = True

        materialised_samples = list(samples)
        if shard_id_sequence is not None and len(shard_id_sequence) != len(
            materialised_samples
        ):
            raise ValueError("shard_ids must have one entry per input row")

        unique_ids: list[int] = []
        unique_shards: list[int] = []
        seen: set[int] = set()
        duplicates = 0
        need_segments = need_segments_from_argument
        node_count = (
            max(shard_id_sequence) + 1
            if shard_id_sequence is not None and shard_id_sequence
            else 1
        )
        class_sample_ids = [[] for _ in range(self.class_count)]
        class_targets = [[] for _ in range(self.class_count)]
        class_valid_counts = [0] * self.class_count
        shard_position_tracker = (
            [[None for _ in range(node_count)] for _ in range(self.class_count)]
            if need_segments
            else None
        )

        for row_index, sample in enumerate(materialised_samples):
            sample_id, raw_labels = sample
            if not isinstance(sample_id, int) or isinstance(sample_id, bool):
                raise TypeError("sample identifiers must be integers")
            if sample_id in seen:
                duplicates += 1
                continue

            if static_shard is not None:
                shard_id = static_shard
            elif shard_id_sequence is not None:
                shard_id = shard_id_sequence[row_index]
            else:
                shard_id = 0
            if not isinstance(shard_id, int) or isinstance(shard_id, bool):
                raise TypeError("shard identifiers must be integers")
            if shard_id < 0:
                raise ValueError("shard identifiers must be nonnegative")

            raw_label_count = len(raw_labels)
            if raw_label_count != self.class_count:
                raise ValueError(
                    f"sample {sample_id} has {raw_label_count} labels, "
                    f"expected {self.class_count}"
                )

            seen.add(sample_id)
            unique_ids.append(sample_id)
            unique_shards.append(shard_id)

            for class_id, label in enumerate(raw_labels):
                if label is None:
                    continue
                if label != 0 and label != 1:
                    raise ValueError(
                        "labels must be None, 0/False, or 1/True"
                    )
                class_sample_ids[class_id].append(sample_id)
                target_buffer = class_targets[class_id]
                target_buffer.append(1 if label == 1 else 0)
                valid_position = class_valid_counts[class_id]
                class_valid_counts[class_id] = valid_position + 1
                if shard_position_tracker is not None:
                    tracker = shard_position_tracker[class_id][shard_id]
                    if tracker is None:
                        shard_position_tracker[class_id][shard_id] = [
                            valid_position,
                            valid_position + 1,
                            True,
                        ]
                    else:
                        if tracker[1] == valid_position:
                            tracker[1] = valid_position + 1
                        else:
                            tracker[2] = False
                            if len(tracker) == 3:
                                tracker.append(
                                    array.array(
                                        "i", range(tracker[0], tracker[1])
                                    )
                                )
                            tracker[3].append(valid_position)

        mappings: list[ClassMapping] = []
        segments: list[ShardGradientSegment] = []

        for class_id in range(self.class_count):
            ids = array.array("i", class_sample_ids[class_id])
            targets = bytearray(class_targets[class_id])
            class_targets[class_id] = targets
            positive_count = sum(targets)
            class_sample_ids[class_id] = ids
            mappings.append(
                ClassMapping(
                    class_id=class_id,
                    sample_ids=ids,
                    targets=targets,
                    valid_count=len(targets),
                    positive_count=positive_count,
                    negative_count=len(targets) - positive_count,
                )
            )

            if shard_position_tracker is None:
                continue
            for shard_id, tracker in enumerate(shard_position_tracker[class_id]):
                if tracker is None:
                    continue
                start, stop, contiguous, *rest = tracker
                positions = None if contiguous else rest[0]
                segments.append(
                    ShardGradientSegment(
                        shard_id=shard_id,
                        class_id=class_id,
                        start=start,
                        stop=stop,
                        class_sample_ids=ids,
                        class_targets=targets,
                        positions=positions,
                    )
                )

        segments_by_class: dict[int, tuple[ShardGradientSegment, ...]] = {
            class_id: () for class_id in range(self.class_count)
        }
        grouped_segments: dict[int, list[ShardGradientSegment]] = {}
        for segment in segments:
            grouped_segments.setdefault(segment.class_id, []).append(segment)
        for class_id, class_segments in grouped_segments.items():
            segments_by_class[class_id] = tuple(class_segments)

        return MappedTable(
            sample_ids=tuple(unique_ids),
            shard_ids=tuple(unique_shards),
            class_mappings=tuple(mappings),
            shard_segments=tuple(segments),
            dropped_duplicate_count=duplicates,
            segments_by_class=segments_by_class,
        )

    def merge_shards(self, shards: Sequence[Sequence[Sample]]) -> MappedTable:
        """Merge feature shards while retaining each row's origin shard."""

        samples: list[Sample] = []
        shard_id_list: list[int] = []
        for shard_id, shard in enumerate(shards):
            for sample in shard:
                samples.append(sample)
                shard_id_list.append(shard_id)
        return self.build(
            samples,
            shard_id_list,
            build_gradient_segments=True,
        )


def reference_full_table(
    samples: Iterable[Sample], class_count: int
) -> MappedTable:
    """Whole-table reference used by acceptance tests and benchmarks."""

    return MultiLabelMapper(class_count).build(samples)


def route_class_gradients(
    table: MappedTable,
    class_id: int,
    class_gradients: Sequence[float],
) -> dict[int, list[float]]:
    """Split a complete per-class gradient vector by shard ownership."""

    if class_id < 0 or class_id >= table.class_count:
        raise ValueError("class_id is outside the mapped table")
    if len(class_gradients) != table.class_mappings[class_id].valid_count:
        raise ValueError("class_gradients must contain one value per valid label")

    class_segments = table.segments_for_class(class_id)
    result = {
        segment.shard_id: [0.0] * (segment.stop - segment.start)
        if segment.positions is None
        else [0.0] * len(segment.positions)
        for segment in class_segments
    }
    for segment in class_segments:
        target = result[segment.shard_id]
        if segment.positions is None:
            target[:] = class_gradients[segment.start:segment.stop]
            continue
        target[:] = [class_gradients[position] for position in segment.positions]
    return result


def binary_sigmoid_gradients(
    table: MappedTable, class_id: int, logits: Sequence[float]
) -> tuple[float, ...]:
    """Mean BCE-with-logits gradients over exactly the valid class labels."""

    import math

    mapping = table.class_mappings[class_id]
    if len(logits) != mapping.valid_count:
        raise ValueError("logits must contain one value per valid label")
    if mapping.valid_count == 0:
        return ()

    gradients = []
    for logit, target in zip(logits, mapping.targets):
        if logit >= 0:
            probability = 1.0 / (1.0 + math.exp(-logit))
        else:
            exp_logit = math.exp(logit)
            probability = exp_logit / (1.0 + exp_logit)
        gradients.append((probability - target) / mapping.valid_count)
    return tuple(gradients)


def unmerged_reference(
    samples: Iterable[Sample], class_count: int
) -> tuple[
    tuple[tuple[int, ...], ...],
    tuple[int, ...],
    tuple[tuple[int, ...], ...],
]:
    """Straightforward per-class implementation retained for parity checks."""

    table = reference_full_table(samples, class_count)
    identities = tuple(
        tuple(mapping.sample_ids) for mapping in table.class_mappings
    )
    counts = table.valid_counts()
    targets = tuple(
        tuple(mapping.targets) for mapping in table.class_mappings
    )
    return identities, counts, targets
