use dynamic_pointset::{DynamicPointSet, Point, Rect};

#[test]
fn empty_set_and_empty_rectangles_are_safe() {
    let mut set = DynamicPointSet::new();
    assert!(set.is_empty());
    assert_eq!(set.len(), 0);
    assert!(set.query(Rect::all()).is_empty());
    assert_eq!(set.count(Rect::new(0.0, 0.0, 1.0, 1.0)), 0);
    assert!(set.get(0).is_none());
    assert!(!set.remove(0));
    assert!(!set.update(0, 1.0, 2.0));

    let id = set.insert(0.5, 0.5);
    assert_eq!(id, 0);
    assert_eq!(set.len(), 1);
    assert!(set.query(Rect::new(1.0, 0.0, 0.0, 1.0)).is_empty());
    assert!(set.query(Rect::new(0.0, 1.0, 1.0, 0.0)).is_empty());
    assert!(set.query(Rect::new(f64::NAN, 0.0, 1.0, 1.0)).is_empty());
    assert_eq!(set.query(Rect::all()), vec![0]);
}

#[test]
fn rectangle_bounds_are_half_open() {
    let mut set = DynamicPointSet::new();
    let lower_left = set.insert(0.0, 0.0);
    let lower_right = set.insert(10.0, 0.0);
    let upper_left = set.insert(0.0, 10.0);
    let upper_right = set.insert(10.0, 10.0);
    let inside = set.insert(5.0, 7.0);

    let rect = Rect::new(0.0, 0.0, 10.0, 10.0);
    assert_eq!(set.query(rect), vec![lower_left, inside]);
    assert!(!set.query(rect).contains(&upper_left));
    assert!(!rect.contains_xy(10.0, 0.0));
    assert!(!rect.contains_xy(0.0, 10.0));
    assert!(rect.contains_xy(0.0, 0.0));
    assert!(!set.query(rect).contains(&lower_right));
    assert!(!set.query(rect).contains(&upper_right));

    let left_edge = Rect::new(-5.0, -5.0, 0.0, 5.0);
    assert!(set.query(left_edge).is_empty());
    let lower_edge = Rect::new(-5.0, -5.0, 5.0, 0.0);
    assert!(set.query(lower_edge).is_empty());
}

#[test]
fn duplicate_coordinates_keep_independent_identities() {
    let mut set = DynamicPointSet::new();
    let ids: Vec<u64> = (0..5).map(|_| set.insert(2.0, 3.0)).collect();
    assert_eq!(ids, vec![0, 1, 2, 3, 4]);
    assert_eq!(set.query(Rect::new(2.0, 3.0, 2.5, 3.5)), ids);

    assert!(set.remove(2));
    assert_eq!(set.query(Rect::new(2.0, 3.0, 2.5, 3.5)), vec![0, 1, 3, 4]);
    assert_eq!(set.get(2), None);
    assert_eq!(set.get(1), Some(Point::new(2.0, 3.0)));

    let replacement = set.insert(2.0, 3.0);
    assert_eq!(replacement, 5);
    assert_ne!(replacement, 2);
    assert_eq!(
        set.query(Rect::new(2.0, 3.0, 2.5, 3.5)),
        vec![0, 1, 3, 4, 5]
    );

    assert!(set.update(3, 100.0, 100.0));
    assert_eq!(set.query(Rect::new(2.0, 3.0, 2.5, 3.5)), vec![0, 1, 4, 5]);
    assert_eq!(set.query(Rect::new(100.0, 100.0, 101.0, 101.0)), vec![3]);
}

#[test]
fn deletion_never_resurrects_an_old_identity() {
    let mut set = DynamicPointSet::new();
    let a = set.insert(1.0, 1.0);
    let b = set.insert(1.0, 1.0);
    assert!(set.remove(a));
    assert!(!set.remove(a));
    assert!(!set.contains(a));

    for _ in 0..1_000 {
        let id = set.insert(1.0, 1.0);
        assert_ne!(id, a);
        assert_eq!(set.query(Rect::new(1.0, 1.0, 1.1, 1.1)), {
            let mut expected: Vec<_> = set.iter().map(|(id, _)| id).collect();
            expected.retain(|&id| id != a);
            expected
        });
    }
    assert!(set.contains(b));
    assert!(!set.contains(a));
}

#[test]
fn updates_move_only_the_requested_identity() {
    let mut set = DynamicPointSet::new();
    let a = set.insert(0.0, 0.0);
    let b = set.insert(0.0, 0.0);
    assert!(set.update(a, 7.0, 8.0));
    assert_eq!(set.get(a), Some(Point::new(7.0, 8.0)));
    assert_eq!(set.get(b), Some(Point::new(0.0, 0.0)));
    assert_eq!(set.query(Rect::new(0.0, 0.0, 1.0, 1.0)), vec![b]);
    assert_eq!(set.query(Rect::new(7.0, 8.0, 8.0, 9.0)), vec![a]);

    assert!(set.update(b, 7.0, 8.0));
    assert_eq!(set.query(Rect::new(7.0, 8.0, 8.0, 9.0)), vec![a, b]);
    assert!(!set.update(999, 0.0, 0.0));
    assert_eq!(set.query(Rect::new(0.0, 0.0, 1.0, 1.0)), Vec::<u64>::new());
}

#[test]
fn far_and_infinite_queries_are_exact_and_side_effect_free() {
    let mut set = DynamicPointSet::new();
    let a = set.insert(-1.0e300, 1.0e300);
    let b = set.insert(1.0e300, -1.0e300);
    let c = set.insert(0.0, 0.0);

    assert!(set
        .query(Rect::new(1.0e299, 1.0e299, f64::MAX, f64::MAX))
        .is_empty());
    assert_eq!(
        set.query(Rect::new(
            -f64::INFINITY,
            -f64::INFINITY,
            f64::INFINITY,
            f64::INFINITY
        )),
        vec![a, b, c]
    );
    assert_eq!(
        set.query(Rect::new(f64::NEG_INFINITY, 0.0, 0.0, f64::INFINITY)),
        vec![a]
    );
    assert_eq!(
        set.query(Rect::new(0.0, f64::NEG_INFINITY, f64::INFINITY, 0.0)),
        vec![b]
    );

    assert!(set
        .query(Rect::new(9.0e299, 9.0e299, f64::INFINITY, f64::INFINITY))
        .is_empty());
    let d = set.insert(5.0, 6.0);
    assert_eq!(set.query(Rect::new(5.0, 6.0, 6.0, 7.0)), vec![d]);
    assert!(set.remove(d));
    assert_eq!(set.query(Rect::new(5.0, 6.0, 6.0, 7.0)), Vec::<u64>::new());
}

#[test]
fn a_miss_does_not_change_later_updates() {
    let mut set = DynamicPointSet::new();
    let a = set.insert(1.0, 2.0);
    let miss = Rect::new(100.0, 100.0, 200.0, 200.0);
    assert!(set.query(miss).is_empty());
    assert!(set.update(a, 50.0, 60.0));
    assert!(set.query(miss).is_empty());
    assert!(set.insert(300.0, 300.0) > a);
    assert!(set.query(miss).is_empty());
    assert_eq!(set.query(Rect::new(50.0, 60.0, 51.0, 61.0)), vec![a]);
}

#[test]
fn caller_chosen_ids_remain_sorted_and_unique() {
    let mut set = DynamicPointSet::new();
    assert!(set.insert_with_id(100, 1.0, 1.0));
    assert!(set.insert_with_id(2, 1.0, 1.0));
    assert!(set.insert_with_id(50, 1.0, 1.0));
    assert!(!set.insert_with_id(50, 9.0, 9.0));
    assert!(!set.insert_with_id(u64::MAX, 9.0, 9.0));
    assert_eq!(set.query(Rect::new(0.0, 0.0, 2.0, 2.0)), vec![2, 50, 100]);
    assert_eq!(
        set.iter().map(|(id, _)| id).collect::<Vec<_>>(),
        vec![2, 50, 100]
    );
    assert!(set.get(50) == Some(Point::new(1.0, 1.0)));
    assert!(set.delete(2));
    assert_eq!(set.query(Rect::new(0.0, 0.0, 2.0, 2.0)), vec![50, 100]);
}

#[test]
fn non_finite_coordinates_follow_the_half_open_contract() {
    let mut set = DynamicPointSet::new();
    let negative = set.insert(f64::NEG_INFINITY, 0.0);
    let positive = set.insert(f64::INFINITY, 0.0);
    let nan = set.insert(f64::NAN, f64::NAN);
    let finite = set.insert(0.0, 0.0);
    assert_eq!(set.query(Rect::all()), vec![negative, finite]);
    assert_eq!(
        set.query(Rect::new(f64::NEG_INFINITY, -1.0, f64::INFINITY, 1.0)),
        vec![negative, finite]
    );
    assert!(!set.query(Rect::all()).contains(&positive));
    assert!(!set.query(Rect::all()).contains(&nan));
    assert!(set.remove(nan));
    assert!(set.remove(positive));
}

#[test]
fn compact_preserves_membership_and_order() {
    let mut set = DynamicPointSet::new();
    for index in 0..10_000u64 {
        set.insert((index % 101) as f64, (index % 67) as f64);
    }
    for id in (0..10_000u64).step_by(4) {
        assert!(set.remove(id));
    }
    let before = set.snapshot();
    set.compact();
    assert_eq!(set.snapshot(), before);
    assert_eq!(set.len(), 7_500);
    let rect = Rect::new(10.0, 10.0, 50.0, 50.0);
    let expected: Vec<_> = before
        .iter()
        .filter_map(|&(id, point)| rect.contains(point).then_some(id))
        .collect();
    assert_eq!(set.query(rect), expected);
}
