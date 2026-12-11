use dynamic_pointset::{DynamicPointSet, Rect};

struct Rng(u64);

impl Rng {
    fn next_f64(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(2_862_933_555_777_941_757)
            .wrapping_add(3_037_000_493);
        ((self.0 >> 11) as f64) * (1.0 / 9_007_199_254_740_992.0)
    }
}

#[test]
fn index_storage_stays_within_twice_the_point_payload() {
    for count in [1_000usize, 10_000, 100_000] {
        let mut rng = Rng(count as u64 + 1);
        let mut set = DynamicPointSet::with_capacity(count);
        for _ in 0..count {
            set.insert(rng.next_f64() * 1.0e6, rng.next_f64() * 1.0e6);
        }
        assert_eq!(set.len(), count);
        assert_eq!(set.query(Rect::all()).len(), count);
        assert!(
            set.storage_bytes() <= 2 * set.point_data_bytes(),
            "count={count} storage={} payload={} ratio={:.3}",
            set.storage_bytes(),
            set.point_data_bytes(),
            set.storage_ratio()
        );
    }
}

#[test]
fn heavy_deletion_compacts_spare_slots() {
    let mut set = DynamicPointSet::new();
    for index in 0..30_000u64 {
        set.insert(index as f64, (index % 97) as f64);
    }
    for id in 0..27_000u64 {
        assert!(set.remove(id));
    }
    assert_eq!(set.len(), 3_000);
    assert!(
        set.storage_bytes() <= 2 * set.point_data_bytes(),
        "storage={} payload={} ratio={:.3}",
        set.storage_bytes(),
        set.point_data_bytes(),
        set.storage_ratio()
    );
    assert_eq!(set.query(Rect::all()).len(), 3_000);
    assert_eq!(
        set.query(Rect::new(27_000.0, 0.0, 30_000.0, 97.0)).len(),
        3_000
    );
}
