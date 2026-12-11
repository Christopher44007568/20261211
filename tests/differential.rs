use std::collections::{BTreeMap, BTreeSet};

use dynamic_pointset::{DynamicPointSet, Rect};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() as usize) % n
    }
}

fn reference(points: &BTreeMap<u64, (f64, f64)>, rect: Rect) -> Vec<u64> {
    let mut result: Vec<_> = points
        .iter()
        .filter_map(|(&id, &(x, y))| rect.contains_xy(x, y).then_some(id))
        .collect();
    result.sort_unstable();
    result
}

fn check(set: &DynamicPointSet, points: &BTreeMap<u64, (f64, f64)>, rect: Rect) -> Vec<u64> {
    let expected = reference(points, rect);
    let first = set.query(rect);
    let second = set.query_rect(rect);
    assert_eq!(first, expected, "rect={rect:?}");
    assert_eq!(second, first, "repeat query changed result");
    assert_eq!(set.count(rect), expected.len());
    first
}

fn coordinate(rng: &mut Rng) -> f64 {
    (rng.below(1001) as i32 - 500) as f64
}

#[test]
fn random_insert_delete_move_and_query_match_full_filter() {
    for seed in 1..=6u64 {
        let mut rng = Rng(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let mut set = DynamicPointSet::new();
        let mut points = BTreeMap::new();
        let mut active = Vec::new();
        let mut retired = BTreeSet::new();

        for step in 0..12_000 {
            match rng.below(100) {
                0..=39 => {
                    let x = coordinate(&mut rng);
                    let y = coordinate(&mut rng);
                    let id = set.insert(x, y);
                    assert!(points.insert(id, (x, y)).is_none());
                    active.push(id);
                }
                40..=57 if !active.is_empty() => {
                    let at = rng.below(active.len());
                    let id = active.swap_remove(at);
                    assert!(set.remove(id));
                    assert!(points.remove(&id).is_some());
                    retired.insert(id);
                }
                58..=72 if !active.is_empty() => {
                    let id = active[rng.below(active.len())];
                    let x = coordinate(&mut rng);
                    let y = coordinate(&mut rng);
                    assert!(set.update(id, x, y));
                    points.insert(id, (x, y));
                }
                _ => {
                    let a = coordinate(&mut rng);
                    let b = coordinate(&mut rng);
                    let c = coordinate(&mut rng);
                    let d = coordinate(&mut rng);
                    let rect = Rect::new(a.min(b), c.min(d), a.max(b), c.max(d));
                    let result = check(&set, &points, rect);
                    assert!(
                        result.iter().all(|id| !retired.contains(id)),
                        "retired id appeared at step {step}"
                    );
                }
            }

            if step % 997 == 0 {
                let all = check(&set, &points, Rect::all());
                assert_eq!(all.len(), points.len());
                let snapshot: Vec<_> = set.iter().collect();
                let expected: Vec<_> = points
                    .iter()
                    .map(|(&id, &(x, y))| (id, dynamic_pointset::Point::new(x, y)))
                    .collect();
                assert_eq!(snapshot, expected);
            }
        }

        let clone = set.clone();
        for _ in 0..500 {
            let a = coordinate(&mut rng);
            let b = coordinate(&mut rng);
            let rect = Rect::new(a, -1.0e9, b.max(a + 1.0), 1.0e9);
            assert_eq!(set.query(rect), clone.query(rect));
        }
    }
}

#[test]
fn dense_duplicate_coordinates_survive_churn() {
    let mut rng = Rng(0x1234_5678_9abc_def0);
    let mut set = DynamicPointSet::new();
    let mut points = BTreeMap::new();
    let mut active = Vec::new();

    for _ in 0..4_000 {
        let x = rng.below(7) as f64;
        let y = rng.below(5) as f64;
        let id = set.insert(x, y);
        points.insert(id, (x, y));
        active.push(id);
    }
    for _ in 0..2_000 {
        let at = rng.below(active.len());
        let id = active.swap_remove(at);
        assert!(set.remove(id));
        points.remove(&id);
    }
    for _ in 0..2_000 {
        let id = active[rng.below(active.len())];
        let x = rng.below(7) as f64;
        let y = rng.below(5) as f64;
        assert!(set.update(id, x, y));
        points.insert(id, (x, y));
    }

    for x in 0..7 {
        for y in 0..5 {
            let rect = Rect::new(x as f64, y as f64, x as f64 + 1.0, y as f64 + 1.0);
            check(&set, &points, rect);
        }
    }
}

#[test]
fn large_result_is_complete_and_canonically_sorted() {
    let mut set = DynamicPointSet::new();
    let mut points = BTreeMap::new();
    for y in 0..120 {
        for x in 0..250 {
            let id = set.insert(x as f64, y as f64);
            points.insert(id, (x as f64, y as f64));
        }
    }

    let result = check(&set, &points, Rect::new(0.0, 0.0, 250.0, 120.0));
    assert_eq!(result.len(), 30_000);
    assert!(result.windows(2).all(|pair| pair[0] < pair[1]));

    for id in (0..30_000u64).step_by(3) {
        assert!(set.remove(id));
        points.remove(&id);
    }
    let result = check(&set, &points, Rect::all());
    assert_eq!(result.len(), 20_000);
    assert!(result.windows(2).all(|pair| pair[0] < pair[1]));
}
