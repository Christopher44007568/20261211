"""Durable journals, atomic group snapshots, and exactly-once step recovery."""

from __future__ import annotations

import fcntl
import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .core import PlannedGroupStep, apply_planned_group_step, plan_group_step
from .groups import GroupStepRecord, ParamGroup
from .registry import NormRegistry


class InjectedFault(RuntimeError):
    """Test-only fault raised at a controlled recovery boundary."""


class Journal:
    """Append-only JSONL journal with a process-wide file lock."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._thread_lock = threading.Lock()

    def append(self, event_type: str, payload: dict[str, Any]) -> dict[str, Any]:
        event = {
            "seq": self.next_seq(),
            "timestamp": time.time(),
            "type": event_type,
            **payload,
        }
        line = json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n"
        with self._thread_lock:
            with open(self.path, "a", encoding="utf-8") as handle:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
                try:
                    handle.write(line)
                    handle.flush()
                    os.fsync(handle.fileno())
                finally:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        return event

    def next_seq(self) -> int:
        if not self.path.exists():
            return 1
        count = 0
        with open(self.path, "rb") as handle:
            for _ in handle:
                count += 1
        return count + 1

    def read_events(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        events: list[dict[str, Any]] = []
        with open(self.path, "r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    events.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise RuntimeError(f"corrupt journal line {line_number} in {self.path}") from exc
        return events

    def key_payloads(self, event_type: str) -> dict[tuple[int, str], dict[str, Any]]:
        result: dict[tuple[int, str], dict[str, Any]] = {}
        for event in self.read_events():
            if event.get("type") != event_type:
                continue
            key = (int(event["step"]), str(event["group_id"]))
            result[key] = event
        return result


class CheckpointStore:
    """Atomic NumPy snapshots of one group before and after a step."""

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def path_for(self, operation_id: str, phase: str) -> Path:
        if phase not in {"pre", "post"}:
            raise ValueError("phase must be 'pre' or 'post'")
        return self.directory / f"{operation_id}.{phase}.npz"

    def save(self, group: ParamGroup, operation_id: str, phase: str) -> Path:
        path = self.path_for(operation_id, phase)
        temporary = path.with_name(path.name + ".tmp.npz")
        arrays: dict[str, np.ndarray] = {}
        for index, array in enumerate(group.params):
            arrays[f"param_{index}"] = np.asarray(array)
        for index, array in enumerate(group.grads):
            arrays[f"grad_{index}"] = np.asarray(array)
        np.savez(temporary, **arrays)
        os.replace(temporary, path)
        return path

    def load(self, operation_id: str, phase: str) -> dict[str, np.ndarray]:
        path = self.path_for(operation_id, phase)
        with np.load(path, allow_pickle=False) as archive:
            return {name: archive[name].copy() for name in archive.files}

    def restore(self, group: ParamGroup, snapshot: dict[str, np.ndarray]) -> None:
        for index, parameter in enumerate(group.params):
            name = f"param_{index}"
            if name not in snapshot:
                raise KeyError(f"checkpoint missing {name} for group {group.group_id}")
            parameter[...] = snapshot[name]
        for index, gradient in enumerate(group.grads):
            name = f"grad_{index}"
            if name not in snapshot:
                raise KeyError(f"checkpoint missing {name} for group {group.group_id}")
            gradient[...] = snapshot[name]

    def exists(self, operation_id: str, phase: str) -> bool:
        return self.path_for(operation_id, phase).exists()


FaultHook = Callable[[str, ParamGroup, PlannedGroupStep | None], None]


class DurableGroupClipper:
    """Group clipper with write-ahead intent and idempotent commit recovery."""

    def __init__(
        self,
        state_directory: str | Path,
        chunk_elements: int = 16_384,
        fault_hook: FaultHook | None = None,
    ) -> None:
        self.state_directory = Path(state_directory)
        self.state_directory.mkdir(parents=True, exist_ok=True)
        self.journal = Journal(self.state_directory / "journal.jsonl")
        self.checkpoints = CheckpointStore(self.state_directory / "checkpoints")
        self.registry = NormRegistry()
        self.chunk_elements = chunk_elements
        self.fault_hook = fault_hook
        self.apply_attempts = 0
        self._key_locks: dict[tuple[int, str], threading.Lock] = {}
        self._key_locks_guard = threading.Lock()
        self._publish_committed_history()

    def _key_lock(self, key: tuple[int, str]) -> threading.Lock:
        with self._key_locks_guard:
            return self._key_locks.setdefault(key, threading.Lock())

    def _publish_committed_history(self) -> None:
        for event in self.journal.key_payloads("COMMITTED").values():
            record = GroupStepRecord.from_dict(event["record"])
            self.registry.publish(record)

    def _emit_fault(self, point: str, group: ParamGroup, plan: PlannedGroupStep | None) -> None:
        if self.fault_hook is not None:
            self.fault_hook(point, group, plan)

    def _restore_snapshot_if_present(
        self, group: ParamGroup, operation_id: str, phase: str
    ) -> bool:
        if not self.checkpoints.exists(operation_id, phase):
            return False
        snapshot = self.checkpoints.load(operation_id, phase)
        self.checkpoints.restore(group, snapshot)
        return True

    def step_group(
        self,
        group: ParamGroup,
        step: int,
        *,
        fault_point: str | None = None,
    ) -> GroupStepRecord:
        key = (step, group.group_id)
        with self._key_lock(key):
            committed = self.journal.key_payloads("COMMITTED").get(key)
            if committed is not None:
                record = GroupStepRecord.from_dict(committed["record"])
                self._restore_snapshot_if_present(group, record.operation_id, "post")
                record.replayed = True
                self.registry.publish(record)
                return record

            prepared = self.journal.key_payloads("PREPARED").get(key)
            if prepared is not None:
                plan = PlannedGroupStep.from_dict(prepared["plan"])
                # A process can have died after mutation but before COMMITTED.
                # Restore the durable pre-step state before replaying the plan.
                self._restore_snapshot_if_present(group, plan.operation_id, "pre")
                self.apply_attempts += 1
                record = apply_planned_group_step(
                    group,
                    plan,
                    self.chunk_elements,
                    replayed=True,
                )
                self._emit_fault("after_apply", group, plan)
                self.checkpoints.save(group, plan.operation_id, "post")
                self.journal.append(
                    "COMMITTED",
                    {"step": step, "group_id": group.group_id, "record": record.to_dict()},
                )
                self.registry.publish(record)
                return record

            plan = plan_group_step(group, step, self.chunk_elements)
            self.checkpoints.save(group, plan.operation_id, "pre")
            self.journal.append(
                "PREPARED",
                {"step": step, "group_id": group.group_id, "plan": plan.to_dict()},
            )
            self._emit_fault("after_prepare", group, plan)
            if fault_point == "after_prepare":
                raise InjectedFault(f"injected fault after PREPARED for {key}")

            self.apply_attempts += 1
            record = apply_planned_group_step(group, plan, self.chunk_elements)
            self._emit_fault("after_apply", group, plan)
            if fault_point == "after_apply":
                raise InjectedFault(f"injected fault after clip/apply for {key}")

            self.checkpoints.save(group, plan.operation_id, "post")
            self._emit_fault("after_post_checkpoint", group, plan)
            if fault_point == "after_post_checkpoint":
                raise InjectedFault(f"injected fault after post snapshot for {key}")

            self.journal.append(
                "COMMITTED",
                {"step": step, "group_id": group.group_id, "record": record.to_dict()},
            )
            self.registry.publish(record)
            return record

    def recover_group(self, group: ParamGroup, step: int) -> GroupStepRecord:
        return self.step_group(group, step)

    def committed_keys(self) -> set[tuple[int, str]]:
        return set(self.journal.key_payloads("COMMITTED"))

    def prepared_keys(self) -> set[tuple[int, str]]:
        return set(self.journal.key_payloads("PREPARED"))
