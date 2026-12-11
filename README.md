# Stable Partition Batch

Header-only C++17 stable batch partition for move-only records. The result is
two ordered groups plus reproducible error state. Records move exactly once
from the consumed input buffer into uninitialized output storage.

## API

```cpp
#include "stable_partition_batch.hpp"

std::vector<Record> input = load_batch();
auto result = spb::stable_partition_batch(
    std::move(input),
    [](const Record& record) { return record.accept; });

for (Record& record : result.selected) { use(record); }
for (Record& record : result.rejected) { recover(record); }
if (!result.ok()) {
  // result.failure->index is the original input index.
  std::rethrow_exception(result.failure->exception);
}
```

`selected` contains predicate-true records in input order. `rejected` contains
predicate-false records in input order. `RecordBuffer<Record>` is a contiguous,
move-only container with `size`, `empty`, `data`, `begin`, `end`, `operator[]`,
`front`, `back`, `reserve`, `emplace_back`, `push_back`, and `clear`. It avoids
the zero/default initialization performed by `std::vector::resize`, which is
required for the throughput target.

`StablePartitionBatchProcessor` and its alias `BatchPartitioner` reuse options
across consecutive batches:

```cpp
spb::BatchPartitioner partitioner(options);
auto first = partitioner.process(std::move(batch1), predicate);
auto second = partitioner.process(std::move(batch2), predicate);
```

## Exception Contract

Predicate calls are sequential in original input order by default. A predicate
that uses counters, generators, or "throw on call N" is therefore reproducible.
It is invoked at most once per processed record.

If the predicate throws at index `i`:

- `failure->index == i` and `failure->exception` preserves `std::current_exception()`.
- `selected` contains the true records from `[0, i)` in input order.
- `rejected` contains records `[i, n)` in input order. The failing record and
  every record after it remain owned by the result.
- No later predicate call is made on the default serial path.
- `selected.size() + rejected.size() == n` always holds.
- Each input record is referenced by exactly one output slot. Moved-from input
  records are left valid but empty, so destroying the input cannot double-free.

Empty input succeeds without calling the predicate. Duplicate keys have no
special treatment and retain stable order inside each group.

`parallel_predicate` defaults to `false`. Enable it only for a pure, thread-safe
predicate. In that mode workers may evaluate records after the earliest failure
concurrently, but output membership, output order, `failure->index`, and
`predicate_calls` still follow the serial stop-at-first-failure reference.

## Performance And Memory

The fast path parallelizes independent predicate evaluations and record moves.
Classification uses one bit per record; output slots are filled with placement
new, so no record is copied or default-constructed. `scratch_bytes` reports
classification bits, chunk metadata, and parallel classification buffers.

`Options::max_scratch_ratio` defaults to `1.2`. A large batch exceeding the
record-storage budget fails with `std::length_error` before any record moves.
Output record storage is not counted as scratch because it contains the moved
records themselves.

The benchmark compares the parallel path with a single-thread reference that
performs `std::stable_partition` and then extracts both output groups:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/spb_benchmark 1000000 7
```

It verifies both groups, enforces `scratch_ratio <= 1.2`, and exits nonzero if
the measured speedup is below 5x. On the development 20-vCPU machine, one
million 64-byte records measure about 6.2x with a scratch ratio below 0.01.

## Build And Test

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

Tests cover empty input, empty records, duplicate keys, dynamic predicates,
exceptions at the first/middle/last position, parallel exception reproducibility,
oversized tail chunks, consecutive batches of different sizes, non-default-
constructible records, and ownership uniqueness.
