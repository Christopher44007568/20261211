//! Exact set intersection of multiple sorted integer runs.
//!
//! Each input run must be sorted in ascending order, but may contain
//! duplicate values and may have any length (including zero). The result
//! contains each common value exactly once, in ascending order.
//!
//! Guarantees:
//! - Inputs are only read, never mutated.
//! - No state is shared between calls; every call is independent.
//! - Extra memory is bounded by roughly twice the shortest input run
//!   (two reusable buffers of at most `shortest.len()` elements each,
//!   plus O(k) pointers to order the `k` inputs).

/// Classification of an intersection outcome.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntersectionStatus {
    /// No value is common to every run (also returned for zero inputs
    /// or when any input run is empty).
    Empty,
    /// Some, but not all, of the distinct input values are common to
    /// every run.
    Partial,
    /// Every input run consists of exactly the same distinct values;
    /// the intersection covers the full distinct set of every run.
    Full,
}

/// Result of intersecting sorted integer runs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Intersection {
    /// Distinct values present in every input run, ascending.
    members: Vec<i64>,
    status: IntersectionStatus,
}

impl Intersection {
    /// Distinct values common to all runs, in ascending order.
    pub fn members(&self) -> &[i64] {
        &self.members
    }

    /// Classification of the outcome (empty / partial / full).
    pub fn status(&self) -> IntersectionStatus {
        self.status
    }

    /// Number of distinct common values.
    pub fn len(&self) -> usize {
        self.members.len()
    }

    /// Whether the intersection is empty.
    pub fn is_empty(&self) -> bool {
        self.members.is_empty()
    }
}

fn empty_result() -> Intersection {
    Intersection {
        members: Vec::new(),
        status: IntersectionStatus::Empty,
    }
}

/// Distinct values in the non-empty sorted `tail`, given the value
/// that immediately precedes it.
fn distinct_tail(tail: &[i64], prev: i64) -> usize {
    debug_assert!(!tail.is_empty());
    let mut count = (tail[0] != prev) as usize;
    for w in tail.windows(2) {
        count += (w[0] != w[1]) as usize;
    }
    count
}

/// Merge two raw sorted runs (duplicates allowed) into `out`, emitting
/// each common value once. Returns the distinct-value counts of both
/// input runs, counted during the same pass.
fn merge_raw_pair(a: &[i64], b: &[i64], out: &mut Vec<i64>) -> (usize, usize) {
    out.clear();
    out.reserve(a.len().min(b.len()));
    let out_ptr = out.as_mut_ptr();
    let mut out_len = 0usize;
    let (mut i, mut j) = (0usize, 0usize);
    let mut da = 0usize;
    let mut db = 0usize;
    let (mut prev_a, mut prev_b) = (0i64, 0i64);
    if !a.is_empty() {
        da = 1;
        prev_a = a[0];
    }
    if !b.is_empty() {
        db = 1;
        prev_b = b[0];
    }
    let mut last = 0i64;
    let mut have_last = false;
    while i < a.len() && j < b.len() {
        let av = a[i];
        let bv = b[j];
        // Branchless: write every candidate, advance the length only
        // for a match that is not a repeat of the previous emission.
        // Non-emitted slots are overwritten by later writes, and
        // `out_len <= min(a.len(), b.len())` stays in bounds.
        let take = av == bv && (!have_last || av != last);
        unsafe { out_ptr.add(out_len).write(av) };
        out_len += take as usize;
        have_last = have_last || take;
        last = if take { av } else { last };
        da += (av != prev_a) as usize;
        db += (bv != prev_b) as usize;
        prev_a = av;
        prev_b = bv;
        i += (av <= bv) as usize;
        j += (av >= bv) as usize;
    }
    if i < a.len() {
        da += distinct_tail(&a[i..], prev_a);
    }
    if j < b.len() {
        db += distinct_tail(&b[j..], prev_b);
    }
    unsafe { out.set_len(out_len) };
    (da, db)
}

/// Merge deduplicated sorted `a` with raw sorted `b` into `out`,
/// emitting each common value once. Returns the distinct-value count
/// of `b`, counted during the same pass.
fn merge_dedup_raw(a: &[i64], b: &[i64], out: &mut Vec<i64>) -> usize {
    out.clear();
    out.reserve(a.len().min(b.len()));
    let out_ptr = out.as_mut_ptr();
    let mut out_len = 0usize;
    let (mut i, mut j) = (0usize, 0usize);
    let mut db = 0usize;
    let mut prev_b = 0i64;
    if !b.is_empty() {
        db = 1;
        prev_b = b[0];
    }
    while i < a.len() && j < b.len() {
        let av = a[i];
        let bv = b[j];
        unsafe { out_ptr.add(out_len).write(av) };
        out_len += (av == bv) as usize;
        db += (bv != prev_b) as usize;
        prev_b = bv;
        i += (av <= bv) as usize;
        j += (av >= bv) as usize;
    }
    if j < b.len() {
        db += distinct_tail(&b[j..], prev_b);
    }
    unsafe { out.set_len(out_len) };
    db
}

/// Copy the distinct values of a sorted run into `out`.
fn dedup_into(run: &[i64], out: &mut Vec<i64>) {
    out.clear();
    if run.is_empty() {
        return;
    }
    out.reserve(run.len());
    // Branchless compaction: every value is written at the current
    // output position; duplicates simply get overwritten by the next
    // write. `len <= run.len()` keeps every write inside the
    // reservation.
    let ptr = out.as_mut_ptr();
    let mut len = 1usize;
    let mut prev = run[0];
    unsafe { ptr.write(run[0]) };
    for &v in &run[1..] {
        unsafe { ptr.add(len).write(v) };
        len += (v != prev) as usize;
        prev = v;
    }
    unsafe { out.set_len(len) };
}

/// Intersect one contiguous value-range block of every run.
///
/// `runs` must be ordered shortest-first. Returns the deduplicated
/// members and, per run, the distinct-value count. When `count_all`
/// is false the scan stops once the intersection is provably empty
/// and the distinct vector may be short; callers must treat that as
/// "empty result, counts incomplete".
fn intersect_slices(runs: &[&[i64]], count_all: bool) -> (Vec<i64>, Vec<usize>) {
    // Two reusable buffers, each at most runs[0].len() elements, plus
    // one usize per run.
    let mut current: Vec<i64> = Vec::with_capacity(runs[0].len());
    let mut distinct: Vec<usize> = Vec::with_capacity(runs.len());

    if runs.len() == 1 {
        dedup_into(runs[0], &mut current);
        distinct.push(current.len());
        return (current, distinct);
    }

    // The first merge consumes the two shortest raw runs directly,
    // deduplicating on the fly and counting distinct values of both
    // sides in the same pass.
    let (da, db) = merge_raw_pair(runs[0], runs[1], &mut current);
    distinct.push(da);
    distinct.push(db);

    let mut scratch: Vec<i64> = Vec::new();
    for run in &runs[2..] {
        if current.is_empty() && !count_all {
            // Result is final; full distinct counts cannot change the
            // Empty status, so skip the remaining scans.
            break;
        }
        let d = merge_dedup_raw(&current, run, &mut scratch);
        distinct.push(d);
        std::mem::swap(&mut current, &mut scratch);
    }
    (current, distinct)
}

/// Smallest shortest-run length (per thread) that justifies spawning
/// worker threads.
const MIN_BLOCK: usize = 1 << 18;

/// Cap on worker threads to bound scheduling overhead.
const MAX_THREADS: usize = 8;

/// Parallel intersection: split the shortest run into value-disjoint
/// blocks aligned to distinct values, slice every other run at the
/// same values with binary search, and intersect blocks concurrently.
/// Extra memory stays within ~2x the shortest run: per-thread buffers
/// partition the shortest run, and outputs never exceed it in total.
fn intersect_parallel(ordered: &[&[i64]]) -> (Vec<i64>, Vec<usize>) {
    let shortest = ordered[0];
    let k = ordered.len();
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(MAX_THREADS)
        .min(shortest.len() / MIN_BLOCK)
        .max(1);
    if threads <= 1 {
        return intersect_slices(ordered, false);
    }

    // Block boundaries in the shortest run, aligned so no distinct
    // value straddles two blocks.
    let chunk = shortest.len() / threads;
    let mut starts: Vec<usize> = vec![0];
    for _ in 1..threads {
        let mut p = (*starts.last().unwrap() + chunk).min(shortest.len());
        while p < shortest.len() && shortest[p] == shortest[p - 1] {
            p += 1;
        }
        starts.push(p);
    }
    starts.push(shortest.len());
    starts.dedup();
    let blocks = starts.len() - 1;

    // Slice every run at the same boundary values. Because boundaries
    // are distinct values of the shortest run, each value of every run
    // lands in exactly one block, so per-block distinct counts sum to
    // the per-run totals.
    let bounds: Vec<Vec<usize>> = ordered
        .iter()
        .map(|run| {
            starts
                .iter()
                .map(|&p| {
                    if p >= shortest.len() {
                        run.len()
                    } else {
                        run.partition_point(|&v| v < shortest[p])
                    }
                })
                .collect()
        })
        .collect();

    let results: Vec<(Vec<i64>, Vec<usize>)> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..blocks)
            .map(|t| {
                let slices: Vec<&[i64]> = (0..k)
                    .map(|m| &ordered[m][bounds[m][t]..bounds[m][t + 1]])
                    .collect();
                scope.spawn(move || intersect_slices(&slices, true))
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("intersection worker panicked"))
            .collect()
    });

    let total: usize = results.iter().map(|(m, _)| m.len()).sum();
    let mut members: Vec<i64> = Vec::with_capacity(total);
    let mut distinct = vec![0usize; k];
    for (block_members, block_distinct) in results {
        // Blocks are ordered by ascending value ranges, so plain
        // concatenation keeps the output sorted and duplicate-free.
        members.extend_from_slice(&block_members);
        for (acc, d) in distinct.iter_mut().zip(block_distinct) {
            *acc += d;
        }
    }
    (members, distinct)
}

/// Compute the exact set intersection of `runs`.
///
/// Every run must be sorted ascending. Runs are only read. The result
/// holds each common value once, ascending, plus a status classifying
/// the outcome. Calls are fully independent: no state is retained or
/// shared between invocations (worker threads are scoped to a single
/// call and never carry data across calls).
///
/// Processing order is normalized internally (shortest run first), so
/// permuting the input slice never changes the resulting members.
pub fn intersect_sorted_runs(runs: &[&[i64]]) -> Intersection {
    if runs.is_empty() {
        return empty_result();
    }

    // O(k) pointer vector; the data itself is never copied here.
    let mut ordered: Vec<&[i64]> = runs.to_vec();
    ordered.sort_by_key(|run| run.len());

    if ordered[0].is_empty() {
        return empty_result();
    }

    let (members, distinct) = if ordered.len() == 1 {
        intersect_slices(&ordered, false)
    } else {
        intersect_parallel(&ordered)
    };

    let status = if members.is_empty() {
        IntersectionStatus::Empty
    } else if distinct.len() == ordered.len() && distinct.iter().all(|&d| d == members.len()) {
        IntersectionStatus::Full
    } else {
        IntersectionStatus::Partial
    };

    Intersection { members, status }
}
