# run-intersect

Exact set intersection of multiple sorted integer runs (`i64`), delivered
as a self-contained Rust library component.

## API

```rust
use run_intersect::{intersect_sorted_runs, IntersectionStatus};

let a = [1, 1, 2, 3, 5];
let b = [1, 3, 3, 4];
let result = intersect_sorted_runs(&[&a, &b]);
assert_eq!(result.members(), &[1, 3]);
assert_eq!(result.status(), IntersectionStatus::Partial);
```

`intersect_sorted_runs(&[&[i64]]) -> Intersection` takes any number of
ascending-sorted runs (duplicates allowed, any length, including empty)
and returns:

- `members(): &[i64]` — each value common to every run, exactly once,
  ascending.
- `status(): IntersectionStatus` —
  - `Empty`: no common value (also for zero inputs or any empty run),
  - `Partial`: some common values,
  - `Full`: every run has exactly the same distinct values.

## Guarantees

- **Exact membership**: the output set is precise; every member appears
  once. Duplicate-heavy inputs are grouped correctly, including tail
  candidates and extreme values (`i64::MIN` / `i64::MAX`).
- **Order invariance**: runs are normalized internally (shortest first),
  so permuting the input slice never changes the result.
- **Read-only inputs**: runs are borrowed as `&[i64]` and never mutated.
- **Batch isolation**: no state is shared between calls. Worker threads
  are scoped to a single call; results are independently owned.
- **Bounded extra memory**: at most ~2x the shortest input run (two
  reusable merge buffers whose sizes partition the shortest run, plus
  O(k) bookkeeping for k runs).
- **Throughput**: >= 3 GiB/s of input scanned (measured ~13 GiB/s on a
  20-core desktop; large inputs are intersected in parallel over
  value-disjoint blocks, small inputs use a branchless single-pass
  merge).

## Testing

```sh
cargo test                              # functional suite
cargo test --release -- --ignored       # 3 GiB/s throughput benchmark
```
