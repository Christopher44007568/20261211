use tail_dependence::{batch_reference, Focus, Report, TailBudget, TailEstimator};

fn splitmix64(mut state: u64) -> u64 {
    state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn unit_random(seed: u64) -> f64 {
    (splitmix64(seed) >> 11) as f64 / (1_u64 << 53) as f64
}

fn scenario_pairs() -> Vec<(f64, f64)> {
    let mut pairs = Vec::new();
    for i in 0..1200_u64 {
        let x = if i % 17 < 3 {
            (i % 9) as f64
        } else {
            unit_random(i.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x1111)
        };
        let noise = unit_random(i.wrapping_mul(0xbf58_476d_1ce4_e5b9) ^ 0x2222);
        let y = if i % 19 < 3 {
            (i % 11) as f64
        } else {
            x * 0.8 + noise * 0.2
        };
        pairs.push((x, y));
    }

    // Repeated extreme rank groups make tie crossing explicit.
    for level in 0..40_u64 {
        let rank_level = (level % 7) as f64;
        pairs.push((100.0 + rank_level, 200.0 + rank_level));
    }
    pairs
}

fn assert_reports_match(stream: &Report, batch: &Report) {
    assert_eq!(stream.status, batch.status);
    assert_eq!(stream.n, batch.n);
    assert_eq!(stream.direction, batch.direction);
    assert_eq!(stream.primary_quadrant, batch.primary_quadrant);
    assert_eq!(stream.quadrants.len(), batch.quadrants.len());

    for (actual, expected) in stream.quadrants.iter().zip(batch.quadrants.iter()) {
        assert_eq!(actual.key, expected.key);
        assert_eq!(
            actual.joint_count, expected.joint_count,
            "{} joint",
            actual.key
        );
        assert_eq!(
            actual.marginal_x_count, expected.marginal_x_count,
            "{} x marginal",
            actual.key
        );
        assert_eq!(
            actual.marginal_y_count, expected.marginal_y_count,
            "{} y marginal",
            actual.key
        );
        assert_eq!(
            actual.x_endpoint.cutoff_value.map(f64::to_bits),
            expected.x_endpoint.cutoff_value.map(f64::to_bits),
            "{} x cutoff",
            actual.key
        );
        assert_eq!(
            actual.y_endpoint.cutoff_value.map(f64::to_bits),
            expected.y_endpoint.cutoff_value.map(f64::to_bits),
            "{} y cutoff",
            actual.key
        );
        assert!(
            (actual.x_endpoint.average_rank_cutoff.unwrap()
                - expected.x_endpoint.average_rank_cutoff.unwrap())
            .abs()
                < 1e-12,
            "{} x average rank",
            actual.key
        );
        assert!(
            (actual.y_endpoint.average_rank_cutoff.unwrap()
                - expected.y_endpoint.average_rank_cutoff.unwrap())
            .abs()
                < 1e-12,
            "{} y average rank",
            actual.key
        );
        assert!((actual.interval_low.unwrap() - expected.interval_low.unwrap()).abs() < 1e-12);
        assert!((actual.interval_high.unwrap() - expected.interval_high.unwrap()).abs() < 1e-12);
    }
}

#[test]
fn chunked_stream_matches_whole_batch_reference() {
    let pairs = scenario_pairs();
    let budget = TailBudget::count(12).unwrap();
    let mut estimator = TailEstimator::new(budget, 0.95).unwrap();

    let chunk_sizes = [1_usize, 2, 5, 13, 77, 256, 1000];
    let mut start = 0;
    let mut chunk_index = 0;
    while start < pairs.len() {
        let size = chunk_sizes[chunk_index % chunk_sizes.len()];
        let end = (start + size).min(pairs.len());
        estimator.add_pairs(pairs[start..end].iter().copied());
        start = end;
        chunk_index += 1;
    }

    let stream = estimator.report();
    let batch = batch_reference(&pairs, budget, 0.95, Focus::Auto);
    assert_reports_match(&stream, &batch);
}

#[test]
fn empty_sample_is_explicit_and_has_no_fake_tail_event() {
    let estimator = TailEstimator::new(TailBudget::count(3).unwrap(), 0.95).unwrap();
    let report = estimator.report();
    assert_eq!(report.status, "empty");
    assert_eq!(report.n, 0);
    assert_eq!(report.direction, "none");
    for quadrant in &report.quadrants {
        assert_eq!(quadrant.joint_count, 0);
        assert!(quadrant.joint_tail_probability.is_none());
        assert!(quadrant.interval_low.is_none());
        assert!(quadrant.interval_high.is_none());
    }
}

#[test]
fn missing_and_nan_observations_are_not_upper_tail_events() {
    let mut estimator = TailEstimator::new(TailBudget::count(2).unwrap(), 0.95).unwrap();
    estimator.add_record(None, Some(10.0));
    estimator.add_record(Some(10.0), None);
    estimator.add_record(Some(f64::NAN), Some(20.0));
    for value in 0..5_u64 {
        estimator.add_pair(value as f64, value as f64);
    }

    let report = estimator.report();
    assert_eq!(report.records_seen, 8);
    assert_eq!(report.n, 5);
    assert_eq!(report.missing_x, 1);
    assert_eq!(report.missing_y, 1);
    assert_eq!(report.invalid_x, 1);
    assert_eq!(report.invalid_y, 0);
    assert_eq!(report.quadrants[0].joint_count, 2);
}

#[test]
fn increasing_affine_transform_preserves_rank_results() {
    let original = vec![
        (1.0, 10.0),
        (2.0, 20.0),
        (3.0, 30.0),
        (4.0, 40.0),
        (5.0, 50.0),
        (6.0, 60.0),
        (7.0, 70.0),
        (8.0, 80.0),
        (9.0, 90.0),
        (10.0, 100.0),
        (12.0, 120.0),
        (12.0, 120.0),
    ];
    let transformed = original
        .iter()
        .map(|(x, y)| (x * 987_654.321 + 12_345.678, y * 0.000_123 - 7.0))
        .collect::<Vec<_>>();
    let budget = TailBudget::count(2).unwrap();
    let left = batch_reference(&original, budget, 0.95, Focus::Auto);
    let right = batch_reference(&transformed, budget, 0.95, Focus::Auto);

    assert_eq!(left.direction, right.direction);
    for (a, b) in left.quadrants.iter().zip(right.quadrants.iter()) {
        assert_eq!(a.joint_count, b.joint_count);
        assert_eq!(a.marginal_x_count, b.marginal_x_count);
        assert_eq!(a.marginal_y_count, b.marginal_y_count);
        assert!(
            (a.x_endpoint.average_rank_cutoff.unwrap() - b.x_endpoint.average_rank_cutoff.unwrap())
                .abs()
                < 1e-12
        );
        assert!(
            (a.y_endpoint.average_rank_cutoff.unwrap() - b.y_endpoint.average_rank_cutoff.unwrap())
                .abs()
                < 1e-12
        );
        assert_ne!(a.x_endpoint.cutoff_value, b.x_endpoint.cutoff_value);
    }
}

#[test]
fn state_is_bounded_by_active_rank_budget() {
    let budget = TailBudget::count(1_000).unwrap();
    let mut estimator = TailEstimator::new(budget, 0.95).unwrap();
    for i in 0..200_000_u64 {
        let x = unit_random(i.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x3333);
        let y = unit_random(i.wrapping_mul(0xbf58_476d_1ce4_e5b9) ^ 0x4444);
        estimator.add_pair(x, y);
    }
    let report = estimator.report();
    assert_eq!(report.n, 200_000);
    assert!(report.active_rank_levels <= 4_000);
    assert!(report.joint_rank_pairs < 20_000);
}
