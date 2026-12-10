"""Worker execution backends for independent bag shards."""

from __future__ import annotations

import multiprocessing as mp
from array import array
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Iterator, Sequence

from .bags import BagShard
from .native_backend import process_shard_native
from .tables import SparseTable, UpdateCoalescer


class ShardResult:
    __slots__ = ("name", "bag_indices", "outputs", "coalescer", "global_rows")

    def __init__(
        self,
        name: str,
        bag_indices: array,
        outputs: array,
        coalescer: UpdateCoalescer,
        global_rows: array | None = None,
    ) -> None:
        self.name = name
        self.bag_indices = bag_indices
        self.outputs = outputs
        self.coalescer = coalescer
        self.global_rows = global_rows


_PROCESS_TABLE: SparseTable | None = None


def _init_process_worker(table: SparseTable) -> None:
    global _PROCESS_TABLE
    _PROCESS_TABLE = table


def run_shard(shard: BagShard, table: SparseTable) -> ShardResult:
    """Compute one shard's bag outputs and coalesced ID gradients/counts."""
    dim = table.dim
    missing_id = shard.data.missing_id
    coalescer = UpdateCoalescer(dim, slot_hasher=table.slot_hasher)
    outputs = array("d", [0.0]) * (shard.data.num_bags * dim)
    grad_output = shard.grad_output
    ids = shard.data.ids
    coefficients = shard.data.coefficients
    offsets = shard.data.offsets

    native_result = process_shard_native(shard, table)
    if native_result is not None:
        outputs, native_ids, native_counts, global_rows, native_grads = native_result
        coalescer.ids = native_ids
        coalescer.counts = native_counts
        coalescer.grads = native_grads
        coalescer.size = len(native_ids)
        coalescer.slot_hasher = None
        return ShardResult(
            shard.name,
            shard.bag_indices,
            outputs,
            coalescer,
            global_rows,
        )

    for bag in range(shard.data.num_bags):
        start = int(offsets[bag])
        end = int(offsets[bag + 1])
        output_base = bag * dim
        grad_base = bag * dim
        bag_output = [0.0] * dim

        for position in range(start, end):
            feature_id = int(ids[position])
            if feature_id == missing_id:
                continue

            local_row = coalescer.row_for(feature_id)
            coalescer.counts[local_row] = int(coalescer.counts[local_row]) + 1

            coefficient = float(coefficients[position])
            if coefficient == 0.0:
                continue

            table_row = coalescer.table_rows[local_row]
            if table_row < 0:
                table_row = table.row_for(feature_id)
                if table_row < 0:
                    raise RuntimeError(
                        f"feature {feature_id} was not registered before shard execution"
                    )
                coalescer.table_rows[local_row] = table_row
            parameter_base = table_row * dim
            gradient_base = local_row * dim

            for dimension in range(dim):
                bag_output[dimension] += (
                    coefficient * float(table.params[parameter_base + dimension])
                )
                coalescer.grads[gradient_base + dimension] += (
                    coefficient * float(grad_output[grad_base + dimension])
                )

        outputs[output_base : output_base + dim] = array("d", bag_output)

    coalescer.finalize_gradients()
    # The local hash index is no longer needed after flattening.  Dropping the
    # callable also keeps process-pool results picklable for custom hashers.
    coalescer.slot_hasher = None
    return ShardResult(shard.name, shard.bag_indices, outputs, coalescer)


def run_process_shard(shard: BagShard) -> ShardResult:
    if _PROCESS_TABLE is None:
        raise RuntimeError("process worker was not initialized with a SparseTable")
    return run_shard(shard, _PROCESS_TABLE)


class InlinePool:
    backend = "inline"

    def __init__(self, workers: int = 1) -> None:
        self.workers = 1

    def map(self, function: Callable[[BagShard], ShardResult], items: Sequence[BagShard]):
        return [function(item) for item in items]

    def close(self) -> None:
        return None


class ThreadPool:
    backend = "thread"

    def __init__(self, workers: int) -> None:
        self.workers = max(1, int(workers))
        self.executor = ThreadPoolExecutor(max_workers=self.workers)

    def map(
        self,
        function: Callable[[BagShard], ShardResult],
        items: Sequence[BagShard],
    ) -> Iterator[ShardResult]:
        # Preserve canonical completion order while releasing each future and
        # result as soon as the parent has merged it.
        futures = [self.executor.submit(function, item) for item in items]
        for index, future in enumerate(futures):
            result = future.result()
            futures[index] = None
            yield result

    def close(self) -> None:
        self.executor.shutdown(wait=True)


class ProcessPool:
    backend = "process"

    def __init__(self, workers: int, table: SparseTable) -> None:
        self.workers = max(1, int(workers))
        context = mp.get_context("fork")
        self.pool = context.Pool(
            processes=self.workers,
            initializer=_init_process_worker,
            initargs=(table,),
        )

    def map(self, function: Callable[[BagShard], ShardResult], items: Sequence[BagShard]):
        return self.pool.map(function, items)

    def close(self) -> None:
        self.pool.close()
        self.pool.join()
