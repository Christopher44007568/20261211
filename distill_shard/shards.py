"""Teacher shard identity routing, confirmation state, and replay deduplication."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

import numpy as np

from .errors import IdentityError, TeacherShardError, UnconfirmedTeacherError
from .numeric import as_float64


PENDING = "pending"
CONFIRMED = "confirmed"


def natural_sample_key(sample_id: str) -> tuple[object, ...]:
    """Stable ordering that keeps ``sample_2`` before ``sample_10``."""

    text = str(sample_id)
    parts: list[object] = []
    number = ""
    for char in text:
        if char.isdigit():
            number += char
        else:
            if number:
                parts.append((0, int(number)))
                number = ""
            parts.append((1, char))
    if number:
        parts.append((0, int(number)))
    return tuple(parts)


def canonical_sample_order(sample_ids: Iterable[str]) -> list[str]:
    return sorted((str(sample_id) for sample_id in sample_ids), key=natural_sample_key)


def normalize_sample_ids(sample_ids: Iterable[Any], *, name: str = "sample_ids") -> list[str]:
    ids = [str(sample_id) for sample_id in sample_ids]
    if not ids:
        raise ValueError(f"{name} must contain at least one sample")
    if len(set(ids)) != len(ids):
        duplicates = sorted({sid for sid in ids if ids.count(sid) > 1}, key=natural_sample_key)
        raise IdentityError(f"duplicate {name}: {', '.join(duplicates[:8])}")
    return ids


def stable_digest(values: np.ndarray) -> str:
    array = np.ascontiguousarray(values, dtype=np.float64)
    return hashlib.sha256(array.tobytes()).hexdigest()[:16]


@dataclass
class TeacherShard:
    """One teacher output shard.

    Rows are aligned with ``sample_ids``.  ``class_ids`` maps each local column
    to a global class index.  An omitted global class is simply absent from
    ``class_ids``; the registry expands it to negative infinity before the
    temperature softmax.
    """

    shard_id: str
    sample_ids: list[str]
    logits: np.ndarray
    class_ids: list[int] | None = None
    status: str = CONFIRMED
    sequence: int = 0
    delivery_key: str | None = None
    digest: str | None = None
    source: str | None = None

    def __post_init__(self) -> None:
        if not self.shard_id or not isinstance(self.shard_id, str):
            raise TeacherShardError("shard_id must be a non-empty string")
        if self.status not in {PENDING, CONFIRMED}:
            raise TeacherShardError(f"unknown shard status {self.status!r}")
        self.sample_ids = [str(sample_id) for sample_id in self.sample_ids]
        self.logits = as_float64(self.logits, f"shard {self.shard_id} logits")
        if self.logits.ndim != 2:
            raise TeacherShardError(f"shard {self.shard_id} logits must be two-dimensional")
        if len(self.sample_ids) != self.logits.shape[0]:
            raise IdentityError(
                f"shard {self.shard_id} has {len(self.sample_ids)} sample IDs but "
                f"{self.logits.shape[0]} logit rows"
            )
        if self.class_ids is None:
            self.class_ids = list(range(self.logits.shape[1]))
        self.class_ids = [int(class_id) for class_id in self.class_ids]
        if len(self.class_ids) != self.logits.shape[1]:
            raise TeacherShardError(
                f"shard {self.shard_id} has {self.logits.shape[1]} columns but "
                f"{len(self.class_ids)} class IDs"
            )
        if len(set(self.class_ids)) != len(self.class_ids):
            raise TeacherShardError(f"shard {self.shard_id} has duplicate class IDs")
        if any(class_id < 0 for class_id in self.class_ids):
            raise TeacherShardError(f"shard {self.shard_id} has a negative class ID")
        if self.digest is None:
            self.digest = stable_digest(self.logits)
        if self.delivery_key is None:
            self.delivery_key = f"{self.shard_id}:{self.sequence}:{self.digest}"

    @property
    def is_empty(self) -> bool:
        return self.logits.shape[0] == 0 or self.logits.size == 0 or not self.sample_ids

    def to_state(self) -> dict[str, Any]:
        return {
            "shard_id": self.shard_id,
            "sample_ids": list(self.sample_ids),
            "logits": self.logits.tolist(),
            "logits_shape": list(self.logits.shape),
            "class_ids": list(self.class_ids),
            "status": self.status,
            "sequence": self.sequence,
            "delivery_key": self.delivery_key,
            "digest": self.digest,
            "source": self.source,
        }

    @classmethod
    def from_state(cls, state: Mapping[str, Any]) -> "TeacherShard":
        return cls(
            shard_id=str(state["shard_id"]),
            sample_ids=list(state["sample_ids"]),
            logits=_restore_logits(state),
            class_ids=list(state.get("class_ids") or []),
            status=str(state.get("status", CONFIRMED)),
            sequence=int(state.get("sequence", 0)),
            delivery_key=state.get("delivery_key"),
            digest=state.get("digest"),
            source=state.get("source"),
        )


def _restore_logits(state: Mapping[str, Any]) -> np.ndarray:
    array = np.asarray(state["logits"], dtype=np.float64)
    shape = state.get("logits_shape")
    if shape is not None:
        shape_tuple = tuple(int(dimension) for dimension in shape)
        return np.ascontiguousarray(array.reshape(shape_tuple), dtype=np.float64)
    return array


@dataclass(frozen=True)
class DeliveryReceipt:
    delivery_key: str
    shard_id: str
    accepted: bool
    duplicate: bool
    empty: bool
    confirmed: bool
    sample_count: int
    class_count: int


@dataclass(frozen=True)
class ShardRoute:
    shard_id: str
    positions: tuple[int, ...]
    sample_ids: tuple[str, ...]


@dataclass(frozen=True)
class RoutedTeacher:
    teacher_matrix: np.ndarray
    routes: tuple[ShardRoute, ...]


class TeacherRegistry:
    """Confirmed-only index of teacher observations keyed by stable sample ID."""

    def __init__(self, num_classes: int):
        if num_classes <= 0:
            raise ValueError("num_classes must be positive")
        self.num_classes = int(num_classes)
        self.confirmed_shards: dict[str, TeacherShard] = {}
        self.pending_shards: dict[str, TeacherShard] = {}
        self.empty_shards: dict[str, TeacherShard] = {}
        self.observations: dict[str, tuple[np.ndarray, tuple[int, ...], str, str]] = {}
        self.seen_delivery_keys: set[str] = set()
        self.confirmation_sequence = 0
        self.delivery_log: list[DeliveryReceipt] = []

    def offer(self, shard: TeacherShard) -> DeliveryReceipt:
        if max(shard.class_ids or [0], default=-1) >= self.num_classes:
            raise TeacherShardError(
                f"shard {shard.shard_id} references class {max(shard.class_ids)} outside "
                f"num_classes={self.num_classes}"
            )

        key = shard.delivery_key or f"{shard.shard_id}:{shard.sequence}:{shard.digest}"
        duplicate = key in self.seen_delivery_keys
        self.seen_delivery_keys.add(key)

        if shard.is_empty:
            self.empty_shards[shard.shard_id] = shard
            receipt = DeliveryReceipt(
                key, shard.shard_id, accepted=True, duplicate=duplicate, empty=True,
                confirmed=(shard.status == CONFIRMED), sample_count=0, class_count=len(shard.class_ids),
            )
            self.delivery_log.append(receipt)
            return receipt

        if shard.status == PENDING:
            self.pending_shards[shard.shard_id] = shard
            receipt = DeliveryReceipt(
                key, shard.shard_id, accepted=True, duplicate=duplicate, empty=False,
                confirmed=False, sample_count=len(shard.sample_ids), class_count=len(shard.class_ids),
            )
            self.delivery_log.append(receipt)
            return receipt

        self._index_confirmed(shard, duplicate=duplicate)
        receipt = DeliveryReceipt(
            key, shard.shard_id, accepted=True, duplicate=duplicate, empty=False,
            confirmed=True, sample_count=len(shard.sample_ids), class_count=len(shard.class_ids),
        )
        self.delivery_log.append(receipt)
        return receipt

    def confirm(self, shard_id: str) -> TeacherShard:
        shard = self.pending_shards.pop(shard_id, None)
        if shard is None:
            if shard_id in self.confirmed_shards:
                return self.confirmed_shards[shard_id]
            raise TeacherShardError(f"no pending teacher shard {shard_id!r}")
        self.confirmation_sequence += 1
        shard.status = CONFIRMED
        self._index_confirmed(shard, duplicate=False)
        return shard

    def _index_confirmed(self, shard: TeacherShard, *, duplicate: bool) -> None:
        self.confirmed_shards[shard.shard_id] = shard
        class_tuple = tuple(shard.class_ids or [])
        for row_index, sample_id in enumerate(shard.sample_ids):
            existing = self.observations.get(sample_id)
            if existing is not None and existing[3] != shard.delivery_key and not duplicate:
                raise IdentityError(
                    f"sample {sample_id!r} is supplied by both {existing[2]!r} and "
                    f"{shard.shard_id!r}; sample identities must map to one teacher output"
                )
            self.observations[sample_id] = (
                np.ascontiguousarray(shard.logits[row_index], dtype=np.float64),
                class_tuple,
                shard.shard_id,
                shard.delivery_key or "",
            )

    def pending_sample_ids(self) -> list[str]:
        ids: list[str] = []
        for shard in self.pending_shards.values():
            ids.extend(shard.sample_ids)
        return canonical_sample_order(ids)

    def missing_sample_ids(self, sample_ids: Iterable[str]) -> list[str]:
        return [sid for sid in sample_ids if sid not in self.observations]

    def build_dense_teacher(
        self,
        sample_ids: Iterable[str],
        *,
        require_all_confirmed: bool = True,
    ) -> tuple[np.ndarray, list[str]]:
        ids = [str(sample_id) for sample_id in sample_ids]
        missing = self.missing_sample_ids(ids)
        if missing and require_all_confirmed:
            pending = set(self.pending_sample_ids())
            raise UnconfirmedTeacherError(missing, [sid for sid in missing if sid in pending])

        matrix = np.full((len(ids), self.num_classes), -np.inf, dtype=np.float64)
        aligned: list[str] = []
        for row, sample_id in enumerate(ids):
            observation = self.observations.get(sample_id)
            if observation is None:
                continue
            local_logits, class_ids, _shard_id, _key = observation
            if len(class_ids) != local_logits.shape[0]:
                raise TeacherShardError(f"teacher observation for {sample_id!r} has inconsistent columns")
            matrix[row, np.asarray(class_ids, dtype=np.int64)] = local_logits
            aligned.append(sample_id)
        return np.ascontiguousarray(matrix), aligned

    def build_routed_teacher(self, sample_ids: Iterable[str]) -> RoutedTeacher:
        """Build the dense matrix and group requested rows by source shard."""

        ids = [str(sample_id) for sample_id in sample_ids]
        matrix, _aligned = self.build_dense_teacher(ids)
        positions_by_shard: dict[str, list[int]] = {}
        ids_by_shard: dict[str, list[str]] = {}
        for position, sample_id in enumerate(ids):
            observation = self.observations[sample_id]
            shard_id = observation[2]
            positions_by_shard.setdefault(shard_id, []).append(position)
            ids_by_shard.setdefault(shard_id, []).append(sample_id)
        routes = tuple(
            ShardRoute(
                shard_id=shard_id,
                positions=tuple(positions_by_shard[shard_id]),
                sample_ids=tuple(ids_by_shard[shard_id]),
            )
            for shard_id in positions_by_shard
        )
        return RoutedTeacher(teacher_matrix=matrix, routes=routes)

    def summary(self) -> dict[str, int]:
        return {
            "num_classes": self.num_classes,
            "confirmed_shards": len(self.confirmed_shards),
            "pending_shards": len(self.pending_shards),
            "empty_shards": len(self.empty_shards),
            "confirmed_samples": len(self.observations),
            "pending_samples": len(self.pending_sample_ids()),
            "delivery_events": len(self.delivery_log),
            "duplicate_deliveries": sum(1 for receipt in self.delivery_log if receipt.duplicate),
        }

    def export_state(self) -> dict[str, Any]:
        return {
            "num_classes": self.num_classes,
            "confirmation_sequence": self.confirmation_sequence,
            "seen_delivery_keys": sorted(self.seen_delivery_keys),
            "confirmed_shards": [shard.to_state() for shard in self.confirmed_shards.values()],
            "pending_shards": [shard.to_state() for shard in self.pending_shards.values()],
            "empty_shards": [shard.to_state() for shard in self.empty_shards.values()],
            "delivery_log": [receipt.__dict__ for receipt in self.delivery_log],
        }

    @classmethod
    def from_state(cls, state: Mapping[str, Any]) -> "TeacherRegistry":
        registry = cls(int(state["num_classes"]))
        registry.confirmation_sequence = int(state.get("confirmation_sequence", 0))
        registry.seen_delivery_keys.update(str(key) for key in state.get("seen_delivery_keys", []))
        for shard_state in state.get("confirmed_shards", []):
            shard = TeacherShard.from_state(shard_state)
            registry.confirmed_shards[shard.shard_id] = shard
            registry._index_confirmed(shard, duplicate=True)
        for shard_state in state.get("pending_shards", []):
            shard = TeacherShard.from_state(shard_state)
            registry.pending_shards[shard.shard_id] = shard
        for shard_state in state.get("empty_shards", []):
            shard = TeacherShard.from_state(shard_state)
            registry.empty_shards[shard.shard_id] = shard
        for receipt_state in state.get("delivery_log", []):
            registry.delivery_log.append(DeliveryReceipt(**receipt_state))
        return registry
