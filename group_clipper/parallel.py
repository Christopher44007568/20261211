"""Parallel group runners.

``ThreadGroupClipper`` uses in-process workers and is useful for disjoint
NumPy arrays.  ``ProcessActorClipper`` gives each persistent OS worker a
disjoint partition of groups.  ``ProcessParallelClipper`` is a stateless
process-pool variant used by tests that need returned array state.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import traceback
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np

from .core import DEFAULT_CHUNK_ELEMENTS, process_group
from .groups import GroupStepRecord, ParamGroup


class ThreadGroupClipper:
    def __init__(self, workers: int = 4, chunk_elements: int = DEFAULT_CHUNK_ELEMENTS) -> None:
        if workers < 1:
            raise ValueError("workers must be at least 1")
        self.workers = workers
        self.chunk_elements = chunk_elements

    def step(self, groups: Sequence[ParamGroup], step: int) -> list[GroupStepRecord]:
        if self.workers == 1 or len(groups) <= 1:
            return [process_group(group, step, self.chunk_elements) for group in groups]
        with ThreadPoolExecutor(max_workers=self.workers) as executor:
            futures = [
                executor.submit(process_group, group, step, self.chunk_elements)
                for group in groups
            ]
            return [future.result() for future in futures]


def assign_groups_balanced(groups: Sequence[ParamGroup], workers: int) -> list[list[ParamGroup]]:
    """Assign whole groups to workers, balancing parameter count greedily."""

    partitions: list[list[ParamGroup]] = [[] for _ in range(workers)]
    loads = [0 for _ in range(workers)]
    for group in sorted(groups, key=lambda item: item.parameter_count, reverse=True):
        worker_index = min(range(workers), key=lambda index: loads[index])
        partitions[worker_index].append(group)
        loads[worker_index] += group.parameter_count
    return partitions


def _actor_main(
    worker_id: int,
    local_groups: list[ParamGroup],
    command_queue: mp.Queue,
    result_queue: mp.Queue,
    chunk_elements: int,
) -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    while True:
        command = command_queue.get()
        if command == "stop":
            break
        _, step, return_states = command
        try:
            records: list[GroupStepRecord] = []
            states: dict[str, dict[str, list[np.ndarray]]] = {}
            for group in local_groups:
                record = process_group(group, step, chunk_elements)
                records.append(record)
                if return_states:
                    states[group.group_id] = {
                        "params": [array.copy() for array in group.params],
                        "grads": [array.copy() for array in group.grads],
                    }
            result_queue.put(("ok", worker_id, records, states))
        except BaseException as exc:  # pragma: no cover - propagated to parent
            result_queue.put(
                ("error", worker_id, repr(exc), traceback.format_exc())
            )
            raise


class ProcessActorClipper:
    """Persistent process workers that own disjoint group partitions."""

    def __init__(
        self,
        groups: Sequence[ParamGroup],
        workers: int = 4,
        chunk_elements: int = DEFAULT_CHUNK_ELEMENTS,
    ) -> None:
        if workers < 1:
            raise ValueError("workers must be at least 1")
        if not groups:
            raise ValueError("ProcessActorClipper requires at least one group")

        self.original_order = [group.group_id for group in groups]
        self.workers = min(workers, len(groups))
        self.chunk_elements = chunk_elements
        partitions = assign_groups_balanced(groups, self.workers)
        self.partition_sizes = [sum(group.parameter_count for group in partition) for partition in partitions]
        self._command_queues: list[mp.Queue] = []
        self._result_queue: mp.Queue = mp.Queue()
        self._processes: list[mp.Process] = []
        self.last_states: dict[int, dict[str, dict[str, list[np.ndarray]]]] = {}

        context = mp.get_context("fork")
        for worker_id, partition in enumerate(partitions):
            command_queue: mp.Queue = context.Queue()
            process = context.Process(
                target=_actor_main,
                args=(worker_id, partitions[worker_id], command_queue, self._result_queue, chunk_elements),
                name=f"group-clipper-worker-{worker_id}",
            )
            process.start()
            self._command_queues.append(command_queue)
            self._processes.append(process)

    def step(
        self,
        step: int,
        *,
        return_states: bool = False,
        timeout: float | None = 60.0,
    ) -> list[GroupStepRecord]:
        for command_queue in self._command_queues:
            command_queue.put(("step", step, return_states))

        records_by_id: dict[str, GroupStepRecord] = {}
        states: dict[str, dict[str, list[np.ndarray]]] = {}
        for _ in self._processes:
            response = self._result_queue.get(timeout=timeout)
            status, worker_id, payload_records, payload_states = response
            if status == "error":
                raise RuntimeError(f"worker {worker_id} failed: {payload_records}\n{payload_states}")
            for record in payload_records:
                if record.group_id in records_by_id:
                    raise RuntimeError(f"duplicate group record {record.group_id}")
                records_by_id[record.group_id] = record
            states.update(payload_states)

        dead = [process.name for process in self._processes if not process.is_alive()]
        if dead:
            raise RuntimeError(f"worker processes exited unexpectedly: {dead}")

        if return_states:
            self.last_states[step] = states
        return [records_by_id[group_id] for group_id in self.original_order]

    def close(self) -> None:
        for command_queue, process in zip(self._command_queues, self._processes):
            try:
                command_queue.put("stop")
            except (BrokenPipeError, OSError):
                pass
        for process in self._processes:
            process.join(timeout=5)
            if process.is_alive():
                process.terminate()
                process.join(timeout=2)
        for queue in [*self._command_queues, self._result_queue]:
            queue.close()
            queue.join_thread()

    def __enter__(self) -> "ProcessActorClipper":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()


@dataclass
class RemoteGroupOutcome:
    record: GroupStepRecord
    params: list[np.ndarray]
    grads: list[np.ndarray]


def _process_group_remote(
    group: ParamGroup,
    step: int,
    chunk_elements: int,
) -> RemoteGroupOutcome:
    record = process_group(group, step, chunk_elements)
    return RemoteGroupOutcome(
        record=record,
        params=[array.copy() for array in group.params],
        grads=[array.copy() for array in group.grads],
    )


class ProcessParallelClipper:
    """Process-pool runner that returns updated arrays to the parent."""

    def __init__(self, workers: int = 4, chunk_elements: int = DEFAULT_CHUNK_ELEMENTS) -> None:
        self.workers = workers
        self.chunk_elements = chunk_elements
        self._executor: ProcessPoolExecutor | None = None

    def __enter__(self) -> "ProcessParallelClipper":
        self._executor = ProcessPoolExecutor(max_workers=self.workers)
        return self

    def step(self, groups: Sequence[ParamGroup], step: int) -> list[GroupStepRecord]:
        if self._executor is None:
            raise RuntimeError("ProcessParallelClipper must be used as a context manager")
        futures = [
            self._executor.submit(_process_group_remote, group, step, self.chunk_elements)
            for group in groups
        ]
        outcomes = [future.result() for future in futures]
        records: list[GroupStepRecord] = []
        for group, outcome in zip(groups, outcomes):
            group.params = outcome.params
            group.grads = outcome.grads
            records.append(outcome.record)
        return records

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None


def run_thread_step(
    groups: Sequence[ParamGroup],
    step: int,
    workers: int,
    chunk_elements: int = DEFAULT_CHUNK_ELEMENTS,
) -> list[GroupStepRecord]:
    return ThreadGroupClipper(workers, chunk_elements).step(groups, step)


def run_process_step(
    groups: Sequence[ParamGroup],
    step: int,
    workers: int,
    chunk_elements: int = DEFAULT_CHUNK_ELEMENTS,
) -> list[GroupStepRecord]:
    with ProcessParallelClipper(workers, chunk_elements) as runner:
        return runner.step(groups, step)
