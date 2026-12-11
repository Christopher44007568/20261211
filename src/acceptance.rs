//! End-to-end acceptance gates executed by `drift-audit acceptance`.

use crate::benchmark::run_benchmark;
use crate::linalg::apply_matrix;
use crate::metric::DriftConfig;
use crate::pipeline::{evaluate_online_batches, evaluate_rows, fit_training};
use crate::rng::DeterministicRng;
use crate::sketch::TrainingAccumulator;
use crate::synth::{
    exact_w1, pairwise_energy_distance, permute_rows, projected_values, transform_rows,
    valid_vectors,
};
use std::cell::RefCell;

#[derive(Clone, Debug)]
pub struct AcceptanceCheck {
    pub name: String,
    pub passed: bool,
    pub detail: String,
}

#[derive(Clone, Debug, Default)]
pub struct AcceptanceReport {
    pub checks: Vec<AcceptanceCheck>,
}

impl AcceptanceReport {
    pub fn overall_pass(&self) -> bool {
        self.checks.iter().all(|check| check.passed)
    }

    pub fn counts(&self) -> (usize, usize, usize) {
        let total = self.checks.len();
        let passed = self.checks.iter().filter(|check| check.passed).count();
        (total, passed, total - passed)
    }

    pub fn to_json(&self) -> String {
        let (total, passed, failed) = self.counts();
        let mut out = String::new();
        out.push_str("{\n");
        out.push_str(&format!("  \"checks_total\": {total},\n"));
        out.push_str(&format!("  \"checks_passed\": {passed},\n"));
        out.push_str(&format!("  \"checks_failed\": {failed},\n"));
        out.push_str(&format!("  \"overall_pass\": {},\n", self.overall_pass()));
        out.push_str("  \"checks\": [\n");
        for (index, check) in self.checks.iter().enumerate() {
            let detail = check
                .detail
                .replace('\\', "\\\\")
                .replace('"', "\\\"")
                .replace('\n', " ");
            out.push_str(&format!(
                "    {{\"name\":\"{}\",\"passed\":{},\"detail\":\"{}\"}}{} \n",
                check.name,
                check.passed,
                detail,
                if index + 1 < self.checks.len() {
                    ","
                } else {
                    ""
                }
            ));
        }
        out.push_str("  ]\n}\n");
        out
    }

    pub fn write_json_file(&self, path: &std::path::Path) -> std::io::Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(path, self.to_json())
    }
}

struct CheckRunner {
    report: RefCell<AcceptanceReport>,
}

impl CheckRunner {
    fn new() -> Self {
        Self {
            report: RefCell::new(AcceptanceReport::default()),
        }
    }

    fn check(&self, name: &str, passed: bool, detail: impl Into<String>) {
        self.report.borrow_mut().checks.push(AcceptanceCheck {
            name: name.to_string(),
            passed,
            detail: detail.into(),
        });
    }

    fn check_result<F>(&self, name: &str, operation: F)
    where
        F: FnOnce() -> Result<(), String>,
    {
        match operation() {
            Ok(()) => self.check(name, true, "ok"),
            Err(error) => self.check(name, false, error),
        }
    }

    fn into_report(self) -> AcceptanceReport {
        self.report.into_inner()
    }
}

fn bootstrap_w1_interval(a: &[f64], b: &[f64], replicates: usize, seed: u64) -> (f64, f64, f64) {
    let mut rng = DeterministicRng::new(seed);
    let mut values = Vec::with_capacity(replicates);
    for _ in 0..replicates {
        let boot_a: Vec<f64> = (0..a.len())
            .map(|_| a[(rng.next_u64() as usize) % a.len().max(1)])
            .collect();
        let boot_b: Vec<f64> = (0..b.len())
            .map(|_| b[(rng.next_u64() as usize) % b.len().max(1)])
            .collect();
        values.push(exact_w1(boot_a, boot_b));
    }
    values.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
    let low_index = ((0.025 * replicates as f64).ceil() as usize).saturating_sub(1);
    let high_index = (((0.975 * replicates as f64).ceil() as usize) - 1).min(replicates - 1);
    (
        values[replicates / 2],
        values[low_index],
        values[high_index],
    )
}

pub fn run() -> AcceptanceReport {
    let runner = CheckRunner::new();
    let config = DriftConfig::default();
    let bundle = crate::synth::build_bundle(2500);
    let d = bundle.dimension;

    runner.check_result("deterministic-repeat-stable", || {
        let first = evaluate_rows(d, &bundle.stable_train, &bundle.stable_online, &config);
        let first_json = first.canonical_json();
        let first_fp = first.fingerprint();
        for _ in 0..4 {
            let again = evaluate_rows(d, &bundle.stable_train, &bundle.stable_online, &config);
            if again.canonical_json() != first_json || again.fingerprint() != first_fp {
                return Err("repeated stable evaluation changed JSON or fingerprint".into());
            }
        }
        if first.verdict != "stable" {
            return Err(format!(
                "stable stress verdict was {} ({})",
                first.verdict, first.reason
            ));
        }
        Ok(())
    });
    runner.check(
        "deterministic-repeat-stable/detail",
        true,
        format!(
            "verdict={} drift_index={:.9} fingerprint={:016x}",
            evaluate_rows(d, &bundle.stable_train, &bundle.stable_online, &config).verdict,
            evaluate_rows(d, &bundle.stable_train, &bundle.stable_online, &config)
                .drift_index
                .unwrap_or(f64::NAN),
            evaluate_rows(d, &bundle.stable_train, &bundle.stable_online, &config).fingerprint()
        ),
    );

    runner.check_result("deterministic-repeat-drift", || {
        let first = evaluate_rows(d, &bundle.drift_train, &bundle.drift_online, &config);
        let json = first.canonical_json();
        for _ in 0..4 {
            let again = evaluate_rows(d, &bundle.drift_train, &bundle.drift_online, &config);
            if again.canonical_json() != json {
                return Err("repeated drift evaluation changed canonical JSON".into());
            }
        }
        if first.verdict != "drift" {
            return Err(format!(
                "drift stress verdict was {} index={:?}",
                first.verdict, first.drift_index
            ));
        }
        Ok(())
    });

    runner.check_result("input-order-and-chunk-invariance", || {
        let original = evaluate_rows(d, &bundle.drift_train, &bundle.drift_online, &config);
        let permuted_train = permute_rows(&bundle.drift_train, 0x0D_4A_00_66);
        let permuted_online = permute_rows(&bundle.drift_online, 0x0D_4A_00_67);
        let permuted = evaluate_rows(d, &permuted_train, &permuted_online, &config);
        if original.verdict != permuted.verdict {
            return Err(format!(
                "order changed verdict {} -> {}",
                original.verdict, permuted.verdict
            ));
        }
        let original_index = original.drift_index.unwrap_or(f64::NAN);
        let permuted_index = permuted.drift_index.unwrap_or(f64::NAN);
        let difference = (original_index - permuted_index).abs();
        if difference > 1.0e-8 {
            return Err(format!(
                "order changed drift index by {difference:.3e}: {original_index:.12} vs {permuted_index:.12}"
            ));
        }

        let chunked_train: Vec<_> = bundle.drift_train.chunks(377).map(<[Option<Vec<f64>>]>::to_vec).collect();
        let chunked_online: Vec<_> = bundle.drift_online.chunks(512).map(<[Option<Vec<f64>>]>::to_vec).collect();
        let fitted = fit_training(d, &chunked_train);
        let chunked = evaluate_online_batches(&fitted, &chunked_online, &config);
        if chunked.verdict != original.verdict {
            return Err(format!("chunking changed verdict to {}", chunked.verdict));
        }
        Ok(())
    });

    runner.check_result("rotation-scale-verdict-invariance-stable", || {
        let identity = evaluate_rows(d, &bundle.stable_train, &bundle.stable_online, &config);
        let transformations = [
            ("rotation", Some(bundle.rotation.as_slice()), 1.0_f64),
            ("rotation-scale-2.3", Some(bundle.rotation.as_slice()), 2.3),
            (
                "rotation-scale-0.37",
                Some(bundle.rotation.as_slice()),
                0.37,
            ),
            (
                "rotation-negative-scale",
                Some(bundle.rotation.as_slice()),
                -1.7,
            ),
            ("scale-4-only", None, 4.0_f64),
            ("scale-0.2-only", None, 0.2_f64),
        ];
        for (label, rotation, scale) in transformations {
            let train = transform_rows(&bundle.stable_train, d, rotation, scale);
            let online = transform_rows(&bundle.stable_online, d, rotation, scale);
            let report = evaluate_rows(d, &train, &online, &config);
            if report.verdict != identity.verdict {
                return Err(format!(
                    "{label} changed stable verdict {} -> {}",
                    identity.verdict, report.verdict
                ));
            }
            let baseline = identity.drift_index.unwrap_or(0.0);
            let changed = report.drift_index.unwrap_or(0.0);
            if (baseline - changed).abs() > 1.0e-3 {
                return Err(format!(
                    "{label} changed stable index too much: {baseline:.9} -> {changed:.9}"
                ));
            }
        }
        Ok(())
    });

    runner.check_result("rotation-scale-verdict-invariance-drift", || {
        let identity = evaluate_rows(d, &bundle.drift_train, &bundle.drift_online, &config);
        if identity.verdict != "drift" {
            return Err(format!("identity drift case is {}", identity.verdict));
        }
        let transformations = [
            ("rotation", Some(bundle.rotation.as_slice()), 1.0_f64),
            ("rotation-scale-2.3", Some(bundle.rotation.as_slice()), 2.3),
            ("rotation-scale-0.37", Some(bundle.rotation.as_slice()), 0.37),
            ("rotation-negative-scale", Some(bundle.rotation.as_slice()), -1.7),
            ("scale-8-only", None, 8.0_f64),
        ];
        for (label, rotation, scale) in transformations {
            let train = transform_rows(&bundle.drift_train, d, rotation, scale);
            let online = transform_rows(&bundle.drift_online, d, rotation, scale);
            let report = evaluate_rows(d, &train, &online, &config);
            if report.verdict != "drift" {
                return Err(format!(
                    "{label} reversed drift verdict: {}",
                    report.verdict
                ));
            }
            let baseline = identity.drift_index.unwrap_or(0.0);
            let changed = report.drift_index.unwrap_or(0.0);
            let relative = if baseline > 1.0e-9 {
                (baseline - changed).abs() / baseline
            } else {
                0.0
            };
            if relative > 1.0e-3 && (baseline - changed).abs() > 1.0e-3 {
                return Err(format!(
                    "{label} changed drift index by relative {relative:.3e}: {baseline:.9} -> {changed:.9}"
                ));
            }
        }
        Ok(())
    });

    runner.check_result("histogram-w1-matches-exact-sample", || {
        let fitted = fit_training(d, &[bundle.drift_train.clone()]);
        let report = evaluate_online_batches(&fitted, &[bundle.drift_online.clone()], &config);
        let mut max_error = 0.0_f64;
        for k in 0..d {
            let train_values = projected_values(&fitted.profile, &bundle.drift_train, Some(k));
            let online_values = projected_values(&fitted.profile, &bundle.drift_online, Some(k));
            let exact = exact_w1(train_values, online_values);
            let estimated = report.distances[k].w1;
            let error = (exact - estimated).abs();
            max_error = max_error.max(error);
            if error > 0.025 {
                return Err(format!(
                    "axis {k} W1 mismatch exact={exact:.9} sketch={estimated:.9} error={error:.3e}"
                ));
            }
        }
        let train_radius = projected_values(&fitted.profile, &bundle.drift_train, None);
        let online_radius = projected_values(&fitted.profile, &bundle.drift_online, None);
        let exact_radius = exact_w1(train_radius, online_radius);
        let estimated_radius = report.distances[d].w1;
        max_error = max_error.max((exact_radius - estimated_radius).abs());
        if (exact_radius - estimated_radius).abs() > 0.035 {
            return Err(format!(
                "radius W1 mismatch exact={exact_radius:.9} sketch={estimated_radius:.9}"
            ));
        }
        runner.check(
            "histogram-w1-max-error",
            true,
            format!("max_abs_error={max_error:.6} radius_exact={exact_radius:.6} radius_sketch={estimated_radius:.6}"),
        );
        Ok(())
    });

    runner.check_result("confidence-interval-close-to-deterministic-bootstrap", || {
        let fitted = fit_training(d, &[bundle.drift_train.clone()]);
        let report = evaluate_online_batches(&fitted, &[bundle.drift_online.clone()], &config);
        let train_radius = projected_values(&fitted.profile, &bundle.drift_train, None);
        let online_radius = projected_values(&fitted.profile, &bundle.drift_online, None);
        let exact_point = exact_w1(train_radius.clone(), online_radius.clone());
        let (bootstrap_median, boot_low, boot_high) =
            bootstrap_w1_interval(&train_radius, &online_radius, 160, 0xC1_0B_00_66);
        let distance = &report.distances[d];
        if !(distance.sampling_ci_low <= distance.w1 && distance.sampling_ci_high >= distance.w1) {
            return Err("delta interval does not contain point estimate".into());
        }
        let width_ratio = if boot_high - boot_low > 1.0e-9 {
            (distance.sampling_ci_high - distance.sampling_ci_low) / (boot_high - boot_low)
        } else {
            0.0
        };
        if !(0.25..=4.0).contains(&width_ratio) {
            return Err(format!(
                "CI width ratio vs bootstrap={width_ratio:.3}; delta=[{d_low:.4},{d_high:.4}] bootstrap=[{boot_low:.4},{boot_high:.4}]",
                d_low = distance.sampling_ci_low,
                d_high = distance.sampling_ci_high
            ));
        }
        if (distance.w1 - exact_point).abs() > 0.035 {
            return Err(format!("sketch point differs from exact W1 by {}", (distance.w1-exact_point).abs()));
        }
        runner.check(
            "confidence-bootstrap-detail",
            true,
            format!(
                "sketch_w1={:.6} delta_ci=[{:.6},{:.6}] bootstrap_median={:.6} bootstrap_ci=[{:.6},{:.6}] width_ratio={:.3}",
                distance.w1,
                distance.sampling_ci_low,
                distance.sampling_ci_high,
                bootstrap_median,
                boot_low,
                boot_high,
                width_ratio
            ),
        );
        Ok(())
    });

    runner.check_result("duplicates-missing-and-counts", || {
        let d = 2;
        let train = vec![
            Some(vec![0.0, 0.0]),
            Some(vec![1.0, 1.0]),
            Some(vec![1.0, 1.0]),
            None,
        ];
        let online = vec![
            Some(vec![1.0, 1.0]),
            Some(vec![1.0, 1.0]),
            Some(vec![2.0, 2.0]),
            None,
            None,
        ];
        let report = evaluate_rows(d, &train, &online, &config);
        if report.training.total_records != 4
            || report.training.missing_records != 1
            || report.training.valid_records != 3
        {
            return Err(format!("training counts wrong: {:?}", report.training));
        }
        if report.online.total_records != 5
            || report.online.missing_records != 2
            || report.online.valid_records != 3
        {
            return Err(format!("online counts wrong: {:?}", report.online));
        }
        if report.status != "ready" {
            return Err(format!("small valid case status {}", report.status));
        }
        Ok(())
    });

    runner.check_result("empty-batches-have-explicit-status", || {
        let empty: crate::synth::OwnedRows = Vec::new();
        let report = evaluate_rows(d, &empty, &bundle.stable_online, &config);
        if report.status != "empty_training" || report.verdict != "indeterminate" {
            return Err(format!(
                "empty training status={} verdict={}",
                report.status, report.verdict
            ));
        }

        let report = evaluate_rows(d, &bundle.stable_train, &empty, &config);
        if report.status != "empty_online" || report.verdict != "indeterminate" {
            return Err(format!(
                "empty online status={} verdict={}",
                report.status, report.verdict
            ));
        }

        let report = evaluate_rows(d, &empty, &empty, &config);
        if report.status != "empty_training" || report.verdict != "indeterminate" {
            return Err("both-empty case did not return explicit status".into());
        }

        let fitted = fit_training(d, &[bundle.stable_train.clone()]);
        let empty_batch = vec![Vec::new()];
        let report = evaluate_online_batches(&fitted, &empty_batch, &config);
        if report.status != "empty_online"
            || report.online.batch_state != "empty_batch_only"
            || report.online.batch_count != 1
            || report.online.empty_batch_count != 1
        {
            return Err(format!(
                "empty chunk state wrong: {:?} {}",
                report.online, report.status
            ));
        }
        Ok(())
    });

    runner.check_result("no-previous-round-result-is-reused", || {
        let fitted = fit_training(d, &[bundle.drift_train.clone()]);
        let drift_round = evaluate_online_batches(&fitted, &[bundle.drift_online.clone()], &config);
        if drift_round.verdict != "drift" {
            return Err(format!("first round verdict {}", drift_round.verdict));
        }
        let empty_round = evaluate_online_batches(&fitted, &[Vec::new()], &config);
        if empty_round.verdict != "indeterminate"
            || empty_round.status != "empty_online"
            || empty_round.drift_robust_ci_low.is_some()
        {
            return Err(format!(
                "empty round inherited drift output: {empty_round:?}"
            ));
        }
        let stable_round =
            evaluate_online_batches(&fitted, &[bundle.stable_online.clone()], &config);
        if stable_round.verdict != "stable" {
            return Err(format!(
                "later stable round verdict {}",
                stable_round.verdict
            ));
        }
        Ok(())
    });

    runner.check_result("single-batch-and-single-vector-states", || {
        let fitted = fit_training(d, &[bundle.stable_train.clone()]);
        let report = evaluate_online_batches(&fitted, &[bundle.stable_online.clone()], &config);
        if report.training.batch_state != "single_batch"
            || report.online.batch_state != "single_batch"
        {
            return Err(format!(
                "batch states {} / {}",
                report.training.batch_state, report.online.batch_state
            ));
        }

        let train_one = vec![Some(vec![0.0; d])];
        let online_one = vec![Some({
            let mut value = vec![0.0; d];
            value[0] = 3.0;
            value
        })];
        let one = evaluate_rows(d, &train_one, &online_one, &config);
        if one.status != "single_valid_sample" || one.verdict != "indeterminate" {
            return Err(format!(
                "single vector status={} verdict={}",
                one.status, one.verdict
            ));
        }
        if one.drift_standard_error.is_some() || one.drift_robust_ci_high.is_some() {
            return Err("single vector incorrectly claimed a confidence interval".into());
        }
        Ok(())
    });

    runner.check_result("independent-energy-distance-invariant-to-common-transform", || {
        let train = valid_vectors(&bundle.stable_train);
        let online = valid_vectors(&bundle.stable_online);
        let train: Vec<Vec<f64>> = train.into_iter().take(220).collect();
        let online: Vec<Vec<f64>> = online.into_iter().take(220).collect();
        let energy_identity = pairwise_energy_distance(&train, &online);

        let transformed_train: Vec<Vec<f64>> = train
            .iter()
            .map(|x| apply_matrix(&bundle.rotation, x, d).into_iter().map(|v| v * 2.0).collect())
            .collect();
        let transformed_online: Vec<Vec<f64>> = online
            .iter()
            .map(|x| apply_matrix(&bundle.rotation, x, d).into_iter().map(|v| v * 2.0).collect())
            .collect();
        let energy_transformed = pairwise_energy_distance(&transformed_train, &transformed_online);
        let scaled_identity = energy_identity * 2.0;
        let error = (energy_transformed - scaled_identity).abs();
        let tolerance = 1.0e-8 * scaled_identity.abs().max(1.0);
        if error > tolerance {
            return Err(format!(
                "energy invariance error {error:.3e}: identity={energy_identity:.12} transformed={energy_transformed:.12}"
            ));
        }
        Ok(())
    });

    runner.check_result("fixed-state-memory-below-25-percent", || {
        let benchmark = run_benchmark(100_000, d, 1);
        let round = &benchmark.rounds[0];
        if round.memory_ratio >= 0.25 {
            return Err(format!(
                "memory ratio {:.6} exceeded 0.25",
                round.memory_ratio
            ));
        }
        Ok(())
    });

    runner.check_result(
        "throughput-path-exceeds-one-million-records-per-second",
        || {
            let benchmark = run_benchmark(200_000, d, 3);
            if benchmark.median_records_per_second < 1_000_000.0 {
                return Err(format!(
                    "median throughput {:.0} rps below gate",
                    benchmark.median_records_per_second
                ));
            }
            runner.check(
                "throughput-quick-detail",
                true,
                format!(
                    "median={:.0} records/s min={:.0} records/s",
                    benchmark.median_records_per_second, benchmark.min_records_per_second
                ),
            );
            Ok(())
        },
    );

    runner.check_result("training-accumulator-rejects-empty-dimension", || {
        if TrainingAccumulator::new(0).is_ok() {
            return Err("zero dimension was accepted".into());
        }
        Ok(())
    });

    runner.into_report()
}
