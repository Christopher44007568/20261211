"""Small real-process worker cluster for the gradient codec chain.

The canonical acceptance runs deterministic in-process workers for fast and
exact trajectory comparison.  This module provides an OS-process boundary
check: each worker owns a contiguous shard, encodes in its own process, and
returns framed bytes through a multiprocessing queue.
"""

from __future__ import annotations

import multiprocessing as mp
from dataclasses import dataclass
from .framing import decode_frame
from .scenario import GradientScenario, shard_bounds
from .session import CodecSession


def _worker_process(
    rank: int,
    parameter_count: int,
    start: int,
    end: int,
    steps: int,
    seed: int,
    worker_count: int,
    reconcile_every: int,
    queue: mp.Queue,
) -> None:
    try:
        scenario = GradientScenario(
            seed=seed,
            parameter_count=parameter_count,
            worker_count=worker_count,
        )
        session = CodecSession(
            worker_id=rank,
            length=end - start,
            reconcile_every=reconcile_every,
        )
        # The deterministic scenario is addressed by global step and index.
        # Each process only encodes its own contiguous shard.
        for step in range(1, steps + 1):
            full_gradient = scenario.gradient(step)
            shard = full_gradient[start:end]
            packet = session.encode_step(shard, step)
            queue.put(
                (
                    "packet",
                    rank,
                    step,
                    packet.main_frame,
                    packet.correction_frame,
                )
            )
        queue.put(("done", rank, 0, None, None))
    except BaseException as error:  # pragma: no cover - reported to coordinator
        queue.put(("error", rank, repr(error), None, None))


@dataclass(frozen=True)
class ProcessClusterResult:
    worker_count: int
    steps: int
    packet_count: int
    correction_frame_count: int
    validated_main_frames: int
    errors: tuple[str, ...]

    @property
    def passed(self) -> bool:
        return (
            not self.errors
            and self.packet_count == self.worker_count * self.steps
            and self.validated_main_frames == self.packet_count
        )


def run_process_cluster(
    *,
    parameter_count: int = 128,
    worker_count: int = 4,
    steps: int = 6,
    seed: int = 20261211,
    reconcile_every: int = 3,
    timeout_seconds: float = 30.0,
) -> ProcessClusterResult:
    if parameter_count < worker_count:
        raise ValueError("parameter_count must be at least worker_count")
    bounds = shard_bounds(parameter_count, worker_count)
    context = mp.get_context("fork")
    queue: mp.Queue = context.Queue()
    processes = [
        context.Process(
            target=_worker_process,
            args=(
                rank,
                parameter_count,
                start,
                end,
                steps,
                seed,
                worker_count,
                reconcile_every,
                queue,
            ),
        )
        for rank, (start, end) in enumerate(bounds)
    ]

    for process in processes:
        process.start()

    packets: list[tuple[int, int, bytes, bytes | None]] = []
    errors: list[str] = []
    done_count = 0
    try:
        while done_count < worker_count:
            kind, rank, step, main_frame, correction_frame = queue.get(
                timeout=timeout_seconds
            )
            if kind == "error":
                errors.append(f"worker {rank}: {step}")
            elif kind == "done":
                done_count += 1
            else:
                packets.append((rank, step, main_frame, correction_frame))
    finally:
        for process in processes:
            process.join(timeout=timeout_seconds)
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)
        queue.close()
        queue.join_thread()

    validated = 0
    correction_count = 0
    for rank, step, main_frame, correction_frame in packets:
        frame = decode_frame(main_frame)
        if frame.worker_id == rank and frame.step == step:
            validated += 1
        if correction_frame is not None:
            decode_frame(correction_frame)
            correction_count += 1

    return ProcessClusterResult(
        worker_count=worker_count,
        steps=steps,
        packet_count=len(packets),
        correction_frame_count=correction_count,
        validated_main_frames=validated,
        errors=tuple(errors),
    )
