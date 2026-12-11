"""Core data model and deterministic grouping rules.

The normalization family is the pair ``(sample_id, group_id)``.  A channel
group is an explicit interval in the channel axis.  Zero-length groups and a
short final interval are first-class identities rather than intervals that are
merged into a neighboring group.
"""

from __future__ import annotations

import hashlib
import json
import math
from array import array
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

from .errors import PlanError, TopologyError


FLOAT64 = "d"
CHECKPOINT_FORMAT = "dcgn-checkpoint/1"
JOURNAL_FORMAT = "dcgn-node-contribution/1"


def canonical_json(value: Any) -> str:
    """Return a stable JSON representation used for fingerprints and journals."""

    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def stable_fingerprint(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def balanced_intervals(total: int, parts: int) -> list[tuple[int, int]]:
    """Split ``[0, total)`` into ``parts`` deterministic contiguous intervals."""

    if total < 0:
        raise ValueError("total must be non-negative")
    if parts <= 0:
        raise ValueError("parts must be positive")

    base, remainder = divmod(total, parts)
    intervals: list[tuple[int, int]] = []
    start = 0
    for index in range(parts):
        size = base + (1 if index < remainder else 0)
        end = start + size
        intervals.append((start, end))
        start = end
    return intervals


@dataclass(frozen=True)
class GroupSpec:
    """One stable channel-group identity and its half-open channel interval."""

    group_id: str | int
    start: int
    end: int

    def __post_init__(self) -> None:
        if not isinstance(self.start, int) or not isinstance(self.end, int):
            raise PlanError("group boundaries must be integers")
        if self.start < 0 or self.end < self.start:
            raise PlanError(
                f"invalid channel interval for group {self.group_id!r}: "
                f"[{self.start}, {self.end})"
            )

    @property
    def size(self) -> int:
        return self.end - self.start

    def to_dict(self) -> dict[str, Any]:
        return {"group_id": self.group_id, "start": self.start, "end": self.end}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "GroupSpec":
        return cls(
            group_id=data["group_id"],
            start=int(data["start"]),
            end=int(data["end"]),
        )


@dataclass(frozen=True)
class GroupPlan:
    """Complete channel partition and numerical epsilon."""

    channels: int
    groups: tuple[GroupSpec, ...]
    eps: float = 1e-5

    def __post_init__(self) -> None:
        if not isinstance(self.channels, int) or self.channels <= 0:
            raise PlanError("channels must be a positive integer")
        if not self.groups:
            raise PlanError("at least one group is required")
        if not isinstance(self.eps, (int, float)) or self.eps <= 0:
            raise PlanError("eps must be positive")

        seen: set[Any] = set()
        assignment = [-1] * self.channels
        for index, group in enumerate(self.groups):
            if group.group_id in seen:
                raise PlanError(f"duplicate group identity: {group.group_id!r}")
            seen.add(group.group_id)
            if group.end > self.channels:
                raise PlanError(
                    f"group {group.group_id!r} ends at {group.end} "
                    f"but channels={self.channels}"
                )
            for channel in range(group.start, group.end):
                if assignment[channel] != -1:
                    owner = self.groups[assignment[channel]].group_id
                    raise PlanError(
                        f"channel {channel} belongs to both {owner!r} and "
                        f"{group.group_id!r}"
                    )
                assignment[channel] = index

        missing = [channel for channel, owner in enumerate(assignment) if owner == -1]
        if missing:
            raise PlanError(f"channel intervals omit channels: {missing[:16]}")

    @classmethod
    def from_num_groups(cls, channels: int, num_groups: int, eps: float = 1e-5) -> "GroupPlan":
        """Create a balanced partition.

        The remainder channels are assigned to the first groups.  When
        ``num_groups > channels``, trailing groups have zero channels and remain
        explicit identities.  The final non-equal interval is never dropped.
        """

        intervals = balanced_intervals(channels, num_groups)
        groups = tuple(
            GroupSpec(group_id=f"g{index:04d}", start=start, end=end)
            for index, (start, end) in enumerate(intervals)
        )
        return cls(channels=channels, groups=groups, eps=eps)

    @classmethod
    def from_sizes(
        cls,
        channels: int,
        sizes: Sequence[int],
        group_ids: Sequence[str | int] | None = None,
        eps: float = 1e-5,
    ) -> "GroupPlan":
        if not sizes:
            raise PlanError("group sizes must not be empty")
        if sum(sizes) != channels:
            raise PlanError(
                f"sum(group sizes)={sum(sizes)} does not match channels={channels}"
            )
        if group_ids is None:
            group_ids = [f"g{index:04d}" for index in range(len(sizes))]
        if len(group_ids) != len(sizes):
            raise PlanError("group_ids and group sizes have different lengths")

        groups: list[GroupSpec] = []
        start = 0
        for group_id, size in zip(group_ids, sizes, strict=True):
            if size < 0:
                raise PlanError("group sizes must be non-negative")
            end = start + size
            groups.append(GroupSpec(group_id=group_id, start=start, end=end))
            start = end
        return cls(channels=channels, groups=tuple(groups), eps=eps)

    @property
    def channel_group_index(self) -> tuple[int, ...]:
        assignment = [-1] * self.channels
        for index, group in enumerate(self.groups):
            for channel in range(group.start, group.end):
                assignment[channel] = index
        return tuple(assignment)

    @property
    def group_ids(self) -> tuple[str | int, ...]:
        return tuple(group.group_id for group in self.groups)

    @property
    def empty_group_ids(self) -> tuple[str | int, ...]:
        return tuple(group.group_id for group in self.groups if group.size == 0)

    def index_of(self, group_id: str | int) -> int:
        for index, group in enumerate(self.groups):
            if group.group_id == group_id:
                return index
        raise PlanError(f"unknown group identity: {group_id!r}")

    def by_id(self, group_id: str | int) -> GroupSpec:
        return self.groups[self.index_of(group_id)]

    def to_dict(self) -> dict[str, Any]:
        return {
            "channels": self.channels,
            "eps": self.eps,
            "groups": [group.to_dict() for group in self.groups],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "GroupPlan":
        return cls(
            channels=int(data["channels"]),
            groups=tuple(GroupSpec.from_dict(item) for item in data["groups"]),
            eps=float(data.get("eps", 1e-5)),
        )

    def fingerprint(self) -> str:
        return stable_fingerprint(self.to_dict())


@dataclass(frozen=True)
class ShardSpec:
    """A rectangular node shard in the sample-by-spatial grid.

    Every shard contains all channels.  Local activation storage uses the
    compact NCHW shape ``(sample_count, channels, spatial_count)``.
    """

    node_id: str
    sample_start: int = 0
    sample_count: int = 1
    spatial_start: int = 0
    spatial_count: int = 1

    def __post_init__(self) -> None:
        if not self.node_id:
            raise TopologyError("node_id must be non-empty")
        for name, value in (
            ("sample_start", self.sample_start),
            ("sample_count", self.sample_count),
            ("spatial_start", self.spatial_start),
            ("spatial_count", self.spatial_count),
        ):
            if not isinstance(value, int) or value < 0:
                raise TopologyError(f"{name} must be a non-negative integer")
        if self.sample_count == 0 or self.spatial_count == 0:
            raise TopologyError("a node shard must contain at least one sample-spatial cell")

    @property
    def sample_end(self) -> int:
        return self.sample_start + self.sample_count

    @property
    def spatial_end(self) -> int:
        return self.spatial_start + self.spatial_count

    @property
    def sample_spatial_cells(self) -> int:
        return self.sample_count * self.spatial_count

    def activation_elements(self, channels: int) -> int:
        return channels * self.sample_spatial_cells

    def activation_bytes(self, channels: int, itemsize: int = 8) -> int:
        return self.activation_elements(channels) * itemsize

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "sample_start": self.sample_start,
            "sample_count": self.sample_count,
            "spatial_start": self.spatial_start,
            "spatial_count": self.spatial_count,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ShardSpec":
        return cls(**{key: data[key] for key in cls.__dataclass_fields__})


def sample_partition(
    node_ids: Sequence[str],
    sample_count: int,
    spatial_count: int,
    sample_sizes: Sequence[int] | None = None,
) -> tuple[ShardSpec, ...]:
    """Partition whole samples across nodes; each node owns all spatial positions."""

    if sample_sizes is None:
        intervals = balanced_intervals(sample_count, len(node_ids))
    else:
        if sum(sample_sizes) != sample_count or len(sample_sizes) != len(node_ids):
            raise TopologyError("sample_sizes must partition sample_count for node_ids")
        starts: list[tuple[int, int]] = []
        start = 0
        for size in sample_sizes:
            starts.append((start, start + size))
            start += size
        intervals = starts

    return tuple(
        ShardSpec(
            node_id=node_id,
            sample_start=start,
            sample_count=end - start,
            spatial_start=0,
            spatial_count=spatial_count,
        )
        for node_id, (start, end) in zip(node_ids, intervals, strict=True)
    )


def spatial_partition(
    node_ids: Sequence[str],
    sample_count: int,
    spatial_count: int,
    spatial_sizes: Sequence[int] | None = None,
) -> tuple[ShardSpec, ...]:
    """Partition spatial positions across nodes; one family can cross nodes."""

    if spatial_sizes is None:
        intervals = balanced_intervals(spatial_count, len(node_ids))
    else:
        if sum(spatial_sizes) != spatial_count or len(spatial_sizes) != len(node_ids):
            raise TopologyError("spatial_sizes must partition spatial_count for node_ids")
        intervals = []
        start = 0
        for size in spatial_sizes:
            intervals.append((start, start + size))
            start += size

    return tuple(
        ShardSpec(
            node_id=node_id,
            sample_start=0,
            sample_count=sample_count,
            spatial_start=start,
            spatial_count=end - start,
        )
        for node_id, (start, end) in zip(node_ids, intervals, strict=True)
    )


def validate_partition(
    shards: Sequence[ShardSpec], sample_count: int, spatial_count: int
) -> None:
    """Validate exact rectangular coverage without overlaps or omitted cells."""

    if not shards:
        raise TopologyError("at least one node shard is required")
    node_ids = [shard.node_id for shard in shards]
    if len(set(node_ids)) != len(node_ids):
        raise TopologyError(f"duplicate node identities: {node_ids}")

    total_cells = sample_count * spatial_count
    marked = bytearray(total_cells)
    counted_cells = 0
    for shard in shards:
        if shard.sample_end > sample_count or shard.spatial_end > spatial_count:
            raise TopologyError(f"shard {shard.node_id!r} lies outside the activation grid")
        counted_cells += shard.sample_spatial_cells
        for sample in range(shard.sample_start, shard.sample_end):
            base = sample * spatial_count
            for spatial in range(shard.spatial_start, shard.spatial_end):
                index = base + spatial
                if marked[index]:
                    raise TopologyError(
                        f"sample-spatial cell ({sample}, {spatial}) is duplicated"
                    )
                marked[index] = 1

    if counted_cells != total_cells or not all(marked):
        raise TopologyError("node shards do not cover the complete activation grid once")


def topology_fingerprint(shards: Sequence[ShardSpec]) -> str:
    return stable_fingerprint([shard.to_dict() for shard in sorted(shards, key=lambda s: s.node_id)])


class AffineParameters:
    """Float64 channel-wise scale and shift parameters."""

    def __init__(self, gamma: Sequence[float] | array[float], beta: Sequence[float] | array[float]):
        self.gamma = array(FLOAT64, gamma)
        self.beta = array(FLOAT64, beta)
        if len(self.gamma) != len(self.beta):
            raise PlanError("gamma and beta must have the same channel length")
        if any(not math.isfinite(value) for value in self.gamma) or any(
            not math.isfinite(value) for value in self.beta
        ):
            raise PlanError("affine parameters must be finite")

    @classmethod
    def identity(cls, channels: int) -> "AffineParameters":
        return cls(array(FLOAT64, [1.0]) * channels, array(FLOAT64, [0.0]) * channels)

    def clone(self) -> "AffineParameters":
        return AffineParameters(self.gamma[:], self.beta[:])

    def to_dict(self) -> dict[str, Any]:
        return {"channels": len(self.gamma), "gamma": list(self.gamma), "beta": list(self.beta)}

@dataclass
class FamilyStats:
    """Mergeable Welford sufficient statistics for one logical family."""

    sample_id: int
    group_id: str | int
    count: int = 0
    mean: float = 0.0
    m2: float = 0.0

    @property
    def variance(self) -> float:
        if self.count == 0:
            return 0.0
        return max(0.0, self.m2 / self.count)

    @property
    def std(self) -> float:
        return self.variance ** 0.5

    def inverse_std(self, eps: float) -> float:
        if self.count == 0:
            return 0.0
        return 1.0 / (self.variance + eps) ** 0.5

    def merge(self, other: "FamilyStats") -> None:
        if (self.sample_id, self.group_id) != (other.sample_id, other.group_id):
            raise PlanError("cannot merge statistics from different group identities")
        if other.count == 0:
            return
        if self.count == 0:
            self.count = other.count
            self.mean = other.mean
            self.m2 = other.m2
            return

        total = self.count + other.count
        delta = other.mean - self.mean
        self.mean = self.mean + delta * (other.count / total)
        self.m2 = (
            self.m2
            + other.m2
            + delta * delta * (self.count * other.count / total)
        )
        self.count = total

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "group_id": self.group_id,
            "count": self.count,
            "mean": self.mean,
            "m2": self.m2,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "FamilyStats":
        return cls(
            sample_id=int(data["sample_id"]),
            group_id=data["group_id"],
            count=int(data["count"]),
            mean=float(data["mean"]),
            m2=float(data["m2"]),
        )


@dataclass
class AffineGradients:
    gamma_grad: array[float]
    beta_grad: array[float]

    @classmethod
    def zeros(cls, channels: int) -> "AffineGradients":
        return cls(array(FLOAT64, [0.0]) * channels, array(FLOAT64, [0.0]) * channels)

    def add(self, other: "AffineGradients") -> None:
        if len(self.gamma_grad) != len(other.gamma_grad):
            raise PlanError("gradient channel lengths differ")
        for index, value in enumerate(other.gamma_grad):
            self.gamma_grad[index] += value
        for index, value in enumerate(other.beta_grad):
            self.beta_grad[index] += value

    def relative_max_error(self, expected: "AffineGradients") -> float:
        return max(
            relative_element_error(self.gamma_grad, expected.gamma_grad),
            relative_element_error(self.beta_grad, expected.beta_grad),
        )


def relative_element_error(actual: Sequence[float], expected: Sequence[float]) -> float:
    """Maximum relative error with a stable absolute floor for near-zero values."""

    worst = 0.0
    for actual_value, expected_value in zip(actual, expected, strict=True):
        scale = max(abs(expected_value), 1e-12)
        worst = max(worst, abs(actual_value - expected_value) / scale)
    return worst


@dataclass
class BatchResult:
    batch_id: str
    plan_fingerprint: str
    topology_fingerprint: str
    family_stats: dict[tuple[int, str | int], FamilyStats]
    gamma_grad: array[float]
    beta_grad: array[float]
    node_outputs: dict[str, array[float]]
    output: array[float] | None
    group_identity_order: tuple[str | int, ...]
    empty_group_ids: tuple[str | int, ...]
    coverage_checks: dict[str, Any] = field(default_factory=dict)

    def stats_for(self, sample_id: int, group_id: str | int) -> FamilyStats:
        return self.family_stats[(sample_id, group_id)]

    def to_summary(self) -> dict[str, Any]:
        return {
            "batch_id": self.batch_id,
            "plan_fingerprint": self.plan_fingerprint,
            "topology_fingerprint": self.topology_fingerprint,
            "group_identity_order": list(self.group_identity_order),
            "empty_group_ids": list(self.empty_group_ids),
            "family_count": len(self.family_stats),
            "zero_count_families": [
                {"sample_id": key[0], "group_id": key[1]}
                for key, stats in self.family_stats.items()
                if stats.count == 0
            ],
            "gamma_grad_max_abs": max(abs(value) for value in self.gamma_grad) if self.gamma_grad else 0.0,
            "beta_grad_max_abs": max(abs(value) for value in self.beta_grad) if self.beta_grad else 0.0,
            "coverage_checks": self.coverage_checks,
        }
