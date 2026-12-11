use feature_drift_audit::csv_io::score_csv;
use feature_drift_audit::linalg::symmetric_eigen;
use feature_drift_audit::metric::DriftConfig;
use feature_drift_audit::pipeline::evaluate_rows;
use feature_drift_audit::synth::{build_bundle, permute_rows, transform_rows};
use std::path::Path;

#[test]
fn eigen_decomposition_sorts_and_sign_canonicalizes() {
    let (values, vectors) = symmetric_eigen(&[1.0, 0.0, 0.0, 2.0], 2);
    assert_eq!(values, vec![2.0, 1.0]);
    assert_eq!(vectors[0], 0.0);
    assert_eq!(vectors[1], 1.0);
    assert_eq!(vectors[2], 1.0);
    assert_eq!(vectors[3], 0.0);
}

#[test]
fn empty_and_single_vectors_return_explicit_states() {
    let config = DriftConfig::default();
    let empty: Vec<Option<Vec<f64>>> = Vec::new();

    let report = evaluate_rows(4, &empty, &empty, &config);
    assert_eq!(report.status, "empty_training");
    assert_eq!(report.verdict, "indeterminate");
    assert!(report.drift_standard_error.is_none());

    let train = vec![Some(vec![0.0; 4])];
    let online = vec![Some(vec![1.0, 0.0, 0.0, 0.0])];
    let report = evaluate_rows(4, &train, &online, &config);
    assert_eq!(report.status, "single_valid_sample");
    assert_eq!(report.verdict, "indeterminate");
    assert!(report.drift_robust_ci_high.is_none());
}

#[test]
fn repeated_evaluation_is_byte_deterministic() {
    let bundle = build_bundle(700);
    let config = DriftConfig::default();
    let first = evaluate_rows(
        bundle.dimension,
        &bundle.drift_train,
        &bundle.drift_online,
        &config,
    );
    let first_json = first.canonical_json();
    let first_fingerprint = first.fingerprint();

    for _ in 0..3 {
        let again = evaluate_rows(
            bundle.dimension,
            &bundle.drift_train,
            &bundle.drift_online,
            &config,
        );
        assert_eq!(again.canonical_json(), first_json);
        assert_eq!(again.fingerprint(), first_fingerprint);
    }
    assert_eq!(first.verdict, "drift");
}

#[test]
fn permutation_and_common_rotation_scale_keep_verdict() {
    let bundle = build_bundle(900);
    let config = DriftConfig::default();

    let original = evaluate_rows(
        bundle.dimension,
        &bundle.drift_train,
        &bundle.drift_online,
        &config,
    );
    assert_eq!(original.verdict, "drift");

    let train = permute_rows(&bundle.drift_train, 0x1234_5678);
    let online = permute_rows(&bundle.drift_online, 0x8765_4321);
    let permuted = evaluate_rows(bundle.dimension, &train, &online, &config);
    assert_eq!(permuted.verdict, original.verdict);
    assert!((permuted.drift_index.unwrap() - original.drift_index.unwrap()).abs() < 1.0e-8);

    let transformed_train = transform_rows(
        &bundle.drift_train,
        bundle.dimension,
        Some(&bundle.rotation),
        -2.5,
    );
    let transformed_online = transform_rows(
        &bundle.drift_online,
        bundle.dimension,
        Some(&bundle.rotation),
        -2.5,
    );
    let transformed = evaluate_rows(
        bundle.dimension,
        &transformed_train,
        &transformed_online,
        &config,
    );
    assert_eq!(transformed.verdict, "drift");
    let relative_change = (transformed.drift_index.unwrap() - original.drift_index.unwrap()).abs()
        / original.drift_index.unwrap();
    assert!(relative_change < 1.0e-3);
}

#[test]
fn csv_example_inputs_cover_header_duplicates_and_missing() {
    let config = DriftConfig::default();
    let stable = score_csv(
        Path::new("examples/data/train.csv"),
        Path::new("examples/data/online-stable.csv"),
        4,
        &config,
    )
    .expect("stable CSV score");
    assert_eq!(stable.status, "ready");
    assert_eq!(stable.verdict, "stable");
    assert_eq!(stable.training.valid_records, 660);
    assert_eq!(stable.online.missing_records, 50);

    let drift = score_csv(
        Path::new("examples/data/train.csv"),
        Path::new("examples/data/online-drift.csv"),
        4,
        &config,
    )
    .expect("drift CSV score");
    assert_eq!(drift.verdict, "drift");
    assert!(drift.drift_index.unwrap() > 0.5);
}
