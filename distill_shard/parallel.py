"""Parallel execution over confirmed teacher-shard row groups."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any, Sequence

import numpy as np

from .native import NativeKDKernel


def even_index_groups(sample_count: int, group_count: int) -> list[np.ndarray]:
    group_count = max(1, min(int(group_count), sample_count))
    boundaries = np.linspace(0, sample_count, group_count + 1, dtype=np.int64)
    return [
        np.arange(int(start), int(stop), dtype=np.int64)
        for start, stop in zip(boundaries[:-1], boundaries[1:])
        if stop > start
    ]


def parallel_native_kd_step(
    kernel: NativeKDKernel,
    x: np.ndarray,
    w1: np.ndarray,
    b1: np.ndarray,
    w2: np.ndarray,
    b2: np.ndarray,
    teacher_logits: np.ndarray,
    temperature: float,
    index_groups: Sequence[np.ndarray] | None = None,
    *,
    max_workers: int = 12,
) -> dict[str, Any]:
    """Run equivalent chunk kernels and reduce to the global batch mean.

    Each chunk kernel computes the mean over its own rows.  Gradients and loss
    are therefore scaled by ``chunk_rows / total_rows`` before reduction.  The
    mathematical objective is unchanged; only floating-point summation order
    and execution parallelism differ.
    """

    total_samples = int(x.shape[0])
    if index_groups is None:
        index_groups = even_index_groups(total_samples, max_workers)
    if not index_groups:
        raise ValueError("at least one non-empty sample group is required")

    student_logits = np.empty((total_samples, w2.shape[1]), dtype=np.float64)
    gradient_sum = {
        "w1": np.zeros_like(w1, dtype=np.float64),
        "b1": np.zeros_like(b1, dtype=np.float64),
        "w2": np.zeros_like(w2, dtype=np.float64),
        "b2": np.zeros_like(b2, dtype=np.float64),
    }
    loss_sum = 0.0

    def run_group(group_index: int, indices: np.ndarray) -> dict[str, Any]:
        index_array = np.asarray(indices, dtype=np.int64)
        if index_array.size == 0:
            raise ValueError("empty shard group cannot run a training step")
        return kernel.step(
            np.ascontiguousarray(x[index_array]),
            w1,
            b1,
            w2,
            b2,
            np.ascontiguousarray(teacher_logits[index_array]),
            temperature,
            thread_count=1,
        )

    workers = min(int(max_workers), len(index_groups))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [
            executor.submit(run_group, group_index, indices)
            for group_index, indices in enumerate(index_groups)
        ]
        outputs = [future.result() for future in futures]

    for indices, output in zip(index_groups, outputs):
        row_count = int(np.asarray(indices).size)
        scale = row_count / float(total_samples)
        position_index = np.asarray(indices, dtype=np.int64)
        student_logits[position_index] = output["student_logits"]
        loss_sum += float(output["loss"]) * scale
        for name in gradient_sum:
            gradient_sum[name] += output["gradients"][name] * scale

    return {
        "loss": float(loss_sum),
        "student_logits": np.ascontiguousarray(student_logits, dtype=np.float64),
        "gradients": gradient_sum,
        "backend": f"native-parallel-shards:{kernel.version}:{workers}workers",
        "worker_count": workers,
        "group_count": len(index_groups),
    }
