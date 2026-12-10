"""Small worker pools used to execute independent row shards."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Iterable, Sequence, TypeVar

T = TypeVar("T")
R = TypeVar("R")


class WorkerPool:
    """Common pool interface.

    ``map`` preserves the order of its input sequence.  The implementation may
    finish tasks out of order, but callers receive results in canonical input
    order and write to disjoint global slices.
    """

    worker_count: int

    def map(self, function: Callable[[T], R], items: Sequence[T] | Iterable[T]) -> list[R]:
        raise NotImplementedError

    def close(self) -> None:
        pass

    def __enter__(self) -> "WorkerPool":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()


class InlineWorkerPool(WorkerPool):
    """Execute shards sequentially on the calling thread."""

    def __init__(self, worker_count: int = 1) -> None:
        self.worker_count = max(1, int(worker_count))

    def map(self, function: Callable[[T], R], items: Sequence[T] | Iterable[T]) -> list[R]:
        return [function(item) for item in items]


class ThreadWorkerPool(WorkerPool):
    """Execute PyTorch shard kernels in a bounded thread pool.

    PyTorch CPU GEMM calls release the Python GIL.  Each shard owns disjoint
    output rows, so no locks or partial-result aggregation are needed.
    """

    def __init__(self, worker_count: int) -> None:
        if worker_count < 1:
            raise ValueError("worker_count must be at least 1")
        self.worker_count = int(worker_count)
        self._executor = ThreadPoolExecutor(
            max_workers=self.worker_count,
            thread_name_prefix="mw-lp-matmul-worker",
        )

    def map(self, function: Callable[[T], R], items: Sequence[T] | Iterable[T]) -> list[R]:
        return list(self._executor.map(function, items))

    def close(self) -> None:
        self._executor.shutdown(wait=False)


def create_worker_pool(worker_count: int, backend: str = "thread") -> WorkerPool:
    """Create a pool for ``worker_count`` row lanes.

    A single worker always uses inline execution.  ``backend="thread"`` is the
    default and is the fastest path for CPU PyTorch shard kernels.
    """
    count = int(worker_count)
    if count < 1:
        raise ValueError("worker_count must be at least 1")
    if backend == "inline" or count == 1:
        return InlineWorkerPool(count)
    if backend == "thread":
        return ThreadWorkerPool(count)
    raise ValueError(f"unsupported worker backend: {backend!r}")
