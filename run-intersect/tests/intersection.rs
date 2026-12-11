use run_intersect::{intersect_sorted_runs, IntersectionStatus};

fn members(runs: &[&[i64]]) -> Vec<i64> {
    intersect_sorted_runs(runs).members().to_vec()
}

#[test]
fn empty_inputs() {
    let r = intersect_sorted_runs(&[]);
    assert!(r.is_empty());
    assert_eq!(r.status(), IntersectionStatus::Empty);

    let a: [i64; 0] = [];
    let b = [1, 2, 3];
    let r = intersect_sorted_runs(&[&a, &b]);
    assert!(r.is_empty());
    assert_eq!(r.status(), IntersectionStatus::Empty);

    let r = intersect_sorted_runs(&[&a, &a, &a]);
    assert!(r.is_empty());
    assert_eq!(r.status(), IntersectionStatus::Empty);
}

#[test]
fn duplicate_values_are_grouped() {
    let a = [1, 1, 1, 2, 2, 3, 3, 3, 3];
    let b = [1, 1, 3, 3, 4, 4, 4];
    let c = [1, 3, 3, 3, 5];
    let r = intersect_sorted_runs(&[&a, &b, &c]);
    assert_eq!(r.members(), &[1, 3]);
    assert_eq!(r.status(), IntersectionStatus::Partial);
}

#[test]
fn extreme_gaps() {
    let a = [i64::MIN, -5, 0, 42, i64::MAX];
    let b = [i64::MIN, i64::MIN + 1, 42, i64::MAX - 1, i64::MAX];
    let c = [i64::MIN, 7, 42, i64::MAX];
    assert_eq!(members(&[&a, &b, &c]), vec![i64::MIN, 42, i64::MAX]);
}

#[test]
fn unequal_lengths() {
    let a = [2];
    let b: Vec<i64> = (0..100_000).collect();
    let c = [1, 2, 3];
    assert_eq!(members(&[&a, &b, &c]), vec![2]);
    assert_eq!(members(&[&b, &c, &a]), vec![2]);
}

#[test]
fn long_tail_single_element() {
    let mut big: Vec<i64> = (0..1_000_000).map(|x| x * 2).collect();
    big.push(2_000_000);
    let tail = [2_000_000i64];
    let other = [-3, 2_000_000];
    assert_eq!(members(&[&big, &tail, &other]), vec![2_000_000]);

    let a: Vec<i64> = (0..500_000).collect();
    let b: Vec<i64> = (250_000..750_000).collect();
    let c = [499_999i64, 800_000];
    assert_eq!(members(&[&a, &b, &c]), vec![499_999]);
}

#[test]
fn input_reordering_is_invariant() {
    let a = [1, 2, 2, 5, 9, 100];
    let b = [2, 5, 5, 5, 9];
    let c = [0, 2, 4, 5, 9, 9, 200];
    let d = [2, 5, 9];
    let expected = members(&[&a, &b, &c, &d]);
    assert_eq!(expected, vec![2, 5, 9]);
    assert_eq!(members(&[&d, &c, &b, &a]), expected);
    assert_eq!(members(&[&b, &d, &a, &c]), expected);
    assert_eq!(members(&[&c, &a, &d, &b]), expected);
}

#[test]
fn inputs_are_read_only() {
    let a = vec![1, 1, 2, 3, 5, 8];
    let b = vec![2, 3, 3, 5];
    let a_snapshot = a.clone();
    let b_snapshot = b.clone();
    let r = intersect_sorted_runs(&[&a, &b]);
    assert_eq!(r.members(), &[2, 3, 5]);
    assert_eq!(a, a_snapshot);
    assert_eq!(b, b_snapshot);
}

#[test]
fn exact_members_not_just_size() {
    // Same size, different members must fail: guard against it.
    let a = [10, 20, 30];
    let b = [10, 20, 31];
    let r = intersect_sorted_runs(&[&a, &b]);
    assert_eq!(r.len(), 2);
    assert_eq!(r.members(), &[10, 20]);
}

#[test]
fn empty_intersection_status() {
    let a = [1, 3, 5];
    let b = [2, 4, 6];
    let r = intersect_sorted_runs(&[&a, &b]);
    assert!(r.is_empty());
    assert_eq!(r.status(), IntersectionStatus::Empty);
}

#[test]
fn full_intersection_status() {
    // Identical distinct sets, with duplicates and reordering of runs.
    let a = [1, 2, 2, 3];
    let b = [1, 1, 2, 3, 3, 3];
    let c = [1, 2, 3];
    let r = intersect_sorted_runs(&[&a, &b, &c]);
    assert_eq!(r.members(), &[1, 2, 3]);
    assert_eq!(r.status(), IntersectionStatus::Full);

    let r2 = intersect_sorted_runs(&[&c, &a, &b]);
    assert_eq!(r2.status(), IntersectionStatus::Full);
}

#[test]
fn batches_do_not_share_state() {
    let a = [1, 2, 3];
    let b = [2, 3, 4];
    let first = intersect_sorted_runs(&[&a, &b]);
    let first_members = first.members().to_vec();

    // A second, unrelated batch must not observe or corrupt the first.
    let c = [7, 8, 9];
    let d = [7];
    let second = intersect_sorted_runs(&[&c, &d]);
    assert_eq!(second.members(), &[7]);

    // The first result is unchanged and still independently owned.
    assert_eq!(first.members(), first_members.as_slice());
    assert_eq!(first.members(), &[2, 3]);

    // Repeating the first batch yields an equal, independent result.
    let repeat = intersect_sorted_runs(&[&a, &b]);
    assert_eq!(repeat, first);
}

#[test]
fn single_run_returns_its_distinct_values() {
    let a = [5, 5, 5, 6, 7, 7];
    let r = intersect_sorted_runs(&[&a]);
    assert_eq!(r.members(), &[5, 6, 7]);
    assert_eq!(r.status(), IntersectionStatus::Full);
}

#[test]
fn randomized_against_reference() {
    // Deterministic xorshift; compare against a HashSet reference.
    let mut state = 0x9E3779B97F4A7C15u64;
    let mut rand = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    for _ in 0..50 {
        let k = 2 + (rand() % 4) as usize;
        let mut runs: Vec<Vec<i64>> = Vec::with_capacity(k);
        for _ in 0..k {
            let n = (rand() % 200) as usize;
            let mut run: Vec<i64> = (0..n).map(|_| (rand() % 60) as i64 - 30).collect();
            run.sort_unstable();
            runs.push(run);
        }
        let refs: Vec<&[i64]> = runs.iter().map(|r| r.as_slice()).collect();
        let got = intersect_sorted_runs(&refs);

        let mut expected: Vec<i64> = runs[0].clone();
        expected.dedup();
        for run in &runs[1..] {
            let set: std::collections::HashSet<i64> = run.iter().copied().collect();
            expected.retain(|v| set.contains(v));
        }
        assert_eq!(got.members(), expected.as_slice(), "runs: {:?}", runs);

        // Members are unique and sorted.
        let mut sorted = got.members().to_vec();
        sorted.dedup();
        assert_eq!(got.members(), sorted.as_slice());
    }
}
