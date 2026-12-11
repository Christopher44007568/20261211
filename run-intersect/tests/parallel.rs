//! Tests that exercise the multi-threaded block path (inputs above
//! the per-thread block threshold).
use run_intersect::{intersect_sorted_runs, IntersectionStatus};

const BIG: usize = 2_000_000;

fn run_from(seed: u64, n: usize, step_mod: u64) -> Vec<i64> {
    let mut state = seed | 1;
    let mut run = Vec::with_capacity(n);
    let mut value = 0i64;
    while run.len() < n {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        value += (state % step_mod) as i64;
        run.push(value);
    }
    run
}

fn reference(runs: &[Vec<i64>]) -> Vec<i64> {
    let mut expected: Vec<i64> = runs[0].clone();
    expected.dedup();
    for run in &runs[1..] {
        let set: std::collections::HashSet<i64> = run.iter().copied().collect();
        expected.retain(|v| set.contains(v));
    }
    expected
}

#[test]
fn parallel_matches_reference() {
    let a = run_from(0xA5A5, BIG, 4);
    let b = run_from(0x5A5A, BIG, 4);
    let c = run_from(0x1234, BIG, 3);
    let runs = vec![a, b, c];
    let refs: Vec<&[i64]> = runs.iter().map(|r| r.as_slice()).collect();
    let got = intersect_sorted_runs(&refs);
    assert_eq!(got.members(), reference(&runs).as_slice());
    assert_eq!(got.status(), IntersectionStatus::Partial);
}

#[test]
fn parallel_reordering_is_invariant() {
    let a = run_from(0x1111, BIG, 4);
    let b = run_from(0x2222, BIG + 500_000, 5);
    let c = run_from(0x3333, BIG, 4);
    let base = intersect_sorted_runs(&[&a, &b, &c]).members().to_vec();
    assert!(!base.is_empty());
    assert_eq!(
        intersect_sorted_runs(&[&c, &a, &b]).members(),
        base.as_slice()
    );
    assert_eq!(
        intersect_sorted_runs(&[&b, &c, &a]).members(),
        base.as_slice()
    );
}

#[test]
fn parallel_duplicate_runs_crossing_blocks() {
    // Massive duplicate plateaus force block-boundary alignment logic.
    let mut a = Vec::with_capacity(BIG);
    for v in 0..10_000i64 {
        for _ in 0..200 {
            a.push(v);
        }
    }
    let b: Vec<i64> = (0..10_000).flat_map(|v| [v, v]).collect();
    let c: Vec<i64> = (0..20_000).map(|v| v / 2).collect();
    let r = intersect_sorted_runs(&[&a, &b, &c]);
    assert_eq!(r.members(), (0..10_000).collect::<Vec<i64>>().as_slice());
    assert_eq!(r.status(), IntersectionStatus::Full);
}

#[test]
fn parallel_full_and_empty_status() {
    let a = run_from(0x7777, BIG, 4);
    let b = a.clone();
    let r = intersect_sorted_runs(&[&a, &b]);
    assert_eq!(r.status(), IntersectionStatus::Full);

    let evens: Vec<i64> = (0..BIG as i64).map(|v| v * 2).collect();
    let odds: Vec<i64> = (0..BIG as i64).map(|v| v * 2 + 1).collect();
    let r = intersect_sorted_runs(&[&evens, &odds]);
    assert!(r.is_empty());
    assert_eq!(r.status(), IntersectionStatus::Empty);
}

#[test]
fn parallel_extreme_values() {
    let mut a = run_from(0x9999, BIG, 4);
    a.insert(0, i64::MIN);
    a.push(i64::MAX);
    let b = vec![i64::MIN, i64::MAX];
    let c = run_from(0x8888, BIG, 4);
    let mut c2 = c.clone();
    c2.insert(0, i64::MIN);
    c2.push(i64::MAX);
    let r = intersect_sorted_runs(&[&a, &b, &c2]);
    assert_eq!(r.members(), &[i64::MIN, i64::MAX]);
}
