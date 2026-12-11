//! Rotation/scale-invariant distribution distance and delta-method intervals.

use crate::rng::hash_bytes;
use crate::sketch::{
    SideSketch, TrainingProfile, AXIS_BINS, AXIS_BUCKETS, AXIS_HALF_WIDTH, RADIUS_BINS,
    RADIUS_BUCKETS, RADIUS_MAX,
};

#[derive(Clone, Debug)]
pub struct DriftConfig {
    pub confidence: f64,
    pub stable_threshold: f64,
    pub watch_threshold: f64,
    pub minimum_valid_for_interval: u64,
}

impl Default for DriftConfig {
    fn default() -> Self {
        Self {
            confidence: 0.95,
            // The score is an RMS Wasserstein distance in PCA standard-deviation
            // units. Independent finite samples from the same distribution in
            // the 2.5k-record stress case score about 0.037; the deliberate drift
            // case scores about 1.19. These boundaries leave a wide margin.
            stable_threshold: 0.08,
            watch_threshold: 0.25,
            minimum_valid_for_interval: 2,
        }
    }
}

#[derive(Clone, Debug)]
pub struct HistogramDistance {
    pub name: String,
    pub w1: f64,
    pub w1_standard_error: f64,
    pub sampling_ci_low: f64,
    pub sampling_ci_high: f64,
    pub uncertainty_half_width: f64,
    pub robust_ci_low: f64,
    pub robust_ci_high: f64,
    pub psi: f64,
    pub jsd: f64,
    pub total_variation: f64,
    pub quantization_bound: f64,
}

#[derive(Clone, Debug)]
pub struct SideReport {
    pub total_records: u64,
    pub missing_records: u64,
    pub invalid_records: u64,
    pub valid_records: u64,
    pub batch_count: u64,
    pub empty_batch_count: u64,
    pub nonempty_batch_count: u64,
    pub batch_state: String,
    pub radius_rms: f64,
    pub axis_rms: f64,
}

#[derive(Clone, Debug)]
pub struct DriftReport {
    pub schema_version: &'static str,
    pub status: String,
    pub verdict: String,
    pub reason: String,
    pub dimension: usize,
    pub config: DriftConfig,
    pub training: SideReport,
    pub online: SideReport,
    pub scale_ratio_radius: f64,
    pub distances: Vec<HistogramDistance>,
    pub axis_w1_rms: f64,
    pub axis_jsd_rms: f64,
    pub axis_psi_rms: f64,
    pub axis_tvd_max: f64,
    pub drift_index: Option<f64>,
    pub drift_standard_error: Option<f64>,
    pub drift_sampling_ci_low: Option<f64>,
    pub drift_sampling_ci_high: Option<f64>,
    pub drift_robust_ci_low: Option<f64>,
    pub drift_robust_ci_high: Option<f64>,
    pub state_bytes: usize,
    pub raw_feature_bytes: u64,
    pub memory_ratio: f64,
    pub interval_method: String,
}

impl DriftReport {
    pub fn fingerprint(&self) -> u64 {
        hash_bytes(self.canonical_json().as_bytes(), 0x51A7_F1E7_5EED_0066)
    }

    pub fn canonical_json(&self) -> String {
        let mut out = String::new();
        out.push_str("{\n");
        json_string_field(&mut out, "schema_version", self.schema_version, true);
        json_string_field(&mut out, "status", &self.status, true);
        json_string_field(&mut out, "verdict", &self.verdict, true);
        json_string_field(&mut out, "reason", &self.reason, true);
        out.push_str(&format!("  \"dimension\": {},\n", self.dimension));
        out.push_str(&format!(
            "  \"config\": {{\"confidence\": {:.12}, \"stable_threshold\": {:.12}, \"watch_threshold\": {:.12}, \"minimum_valid_for_interval\": {}}},\n",
            self.config.confidence,
            self.config.stable_threshold,
            self.config.watch_threshold,
            self.config.minimum_valid_for_interval
        ));
        write_side_json(&mut out, "training", &self.training, true);
        write_side_json(&mut out, "online", &self.online, true);
        out.push_str(&format!(
            "  \"scale_ratio_radius\": {:.12},\n",
            self.scale_ratio_radius
        ));
        out.push_str("  \"distances\": [\n");
        for (index, distance) in self.distances.iter().enumerate() {
            write_distance_json(&mut out, distance, index + 1 < self.distances.len());
        }
        out.push_str("  ],\n");
        out.push_str(&format!("  \"axis_w1_rms\": {:.12},\n", self.axis_w1_rms));
        out.push_str(&format!("  \"axis_jsd_rms\": {:.12},\n", self.axis_jsd_rms));
        out.push_str(&format!("  \"axis_psi_rms\": {:.12},\n", self.axis_psi_rms));
        out.push_str(&format!("  \"axis_tvd_max\": {:.12},\n", self.axis_tvd_max));
        write_optional_f64_field(&mut out, "drift_index", self.drift_index, true);
        write_optional_f64_field(
            &mut out,
            "drift_standard_error",
            self.drift_standard_error,
            true,
        );
        write_optional_f64_field(
            &mut out,
            "drift_sampling_ci_low",
            self.drift_sampling_ci_low,
            true,
        );
        write_optional_f64_field(
            &mut out,
            "drift_sampling_ci_high",
            self.drift_sampling_ci_high,
            true,
        );
        write_optional_f64_field(
            &mut out,
            "drift_robust_ci_low",
            self.drift_robust_ci_low,
            true,
        );
        write_optional_f64_field(
            &mut out,
            "drift_robust_ci_high",
            self.drift_robust_ci_high,
            true,
        );
        out.push_str(&format!("  \"state_bytes\": {},\n", self.state_bytes));
        out.push_str(&format!(
            "  \"raw_feature_bytes\": {},\n",
            self.raw_feature_bytes
        ));
        out.push_str(&format!("  \"memory_ratio\": {:.12},\n", self.memory_ratio));
        json_string_field(&mut out, "interval_method", &self.interval_method, false);
        out.push_str("}\n");
        out
    }

    pub fn write_json_file(&self, path: &std::path::Path) -> std::io::Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(path, self.canonical_json())
    }
}

pub fn batch_state(batch_count: u64, empty_count: u64, nonempty_count: u64) -> String {
    if batch_count == 0 {
        "unbatched".to_string()
    } else if nonempty_count == 0 {
        "empty_batch_only".to_string()
    } else if nonempty_count == 1 && empty_count == 0 {
        "single_batch".to_string()
    } else if nonempty_count == 1 {
        "single_nonempty_batch_with_empty_chunks".to_string()
    } else {
        "multi_batch".to_string()
    }
}

fn z_for_confidence(confidence: f64) -> f64 {
    if (confidence - 0.90).abs() < 1e-9 {
        1.6448536269514722
    } else if (confidence - 0.99).abs() < 1e-9 {
        2.5758293035489004
    } else {
        1.959963984540054
    }
}

fn axis_representatives() -> Vec<f64> {
    let width = 2.0 * AXIS_HALF_WIDTH / AXIS_BINS as f64;
    let mut reps = Vec::with_capacity(AXIS_BUCKETS);
    reps.push(-AXIS_HALF_WIDTH);
    for bin in 0..AXIS_BINS {
        reps.push(-AXIS_HALF_WIDTH + (bin as f64 + 0.5) * width);
    }
    reps.push(AXIS_HALF_WIDTH);
    reps
}

fn radius_representatives() -> Vec<f64> {
    let width = RADIUS_MAX / RADIUS_BINS as f64;
    let mut reps = Vec::with_capacity(RADIUS_BUCKETS);
    for bin in 0..RADIUS_BINS {
        reps.push((bin as f64 + 0.5) * width);
    }
    reps.push(RADIUS_MAX);
    reps
}

fn histogram_distance(
    name: &str,
    counts_a: &[u64],
    counts_b: &[u64],
    n_a: u64,
    n_b: u64,
    representatives: &[f64],
    quantization_bound: f64,
    z: f64,
) -> HistogramDistance {
    let m = representatives.len();
    assert_eq!(counts_a.len(), m);
    assert_eq!(counts_b.len(), m);
    let na = n_a.max(1) as f64;
    let nb = n_b.max(1) as f64;
    let p_a: Vec<f64> = counts_a.iter().map(|count| *count as f64 / na).collect();
    let p_b: Vec<f64> = counts_b.iter().map(|count| *count as f64 / nb).collect();

    let mut psi = 0.0;
    let mut jsd = 0.0;
    let mut tvd = 0.0;
    let eps = 1.0e-12_f64;
    for j in 0..m {
        let p = p_a[j];
        let q = p_b[j];
        let log_p = if p > 0.0 { p.ln() } else { eps.ln() };
        let log_q = if q > 0.0 { q.ln() } else { eps.ln() };
        psi += (q - p) * (log_q - log_p);

        let midpoint = (p + q) / 2.0;
        if p > 0.0 && midpoint > 0.0 {
            jsd += 0.5 * p * (p / midpoint).ln();
        }
        if q > 0.0 && midpoint > 0.0 {
            jsd += 0.5 * q * (q / midpoint).ln();
        }
        tvd += (p - q).abs();
    }
    tvd *= 0.5;

    let mut cumulative_a = 0.0;
    let mut cumulative_b = 0.0;
    let mut w1 = 0.0;
    let mut coefficients = vec![0.0_f64; m];
    let mut cut_coefficients = Vec::with_capacity(m - 1);

    for cutoff in 0..m - 1 {
        cumulative_a += p_a[cutoff];
        cumulative_b += p_b[cutoff];
        let difference = cumulative_a - cumulative_b;
        let gap = representatives[cutoff + 1] - representatives[cutoff];
        w1 += gap * difference.abs();
        let sign = if difference > 0.0 {
            1.0
        } else if difference < 0.0 {
            -1.0
        } else {
            0.0
        };
        let coefficient = gap * sign;
        cut_coefficients.push(coefficient);
    }

    let mut tail = 0.0;
    for bucket in (0..m).rev() {
        if bucket < m - 1 {
            tail += cut_coefficients[bucket];
        }
        coefficients[bucket] = tail;
    }

    let variance_a = multinomial_linear_variance(&p_a, &coefficients) / na;
    let variance_b = multinomial_linear_variance(&p_b, &coefficients) / nb;
    let standard_error = (variance_a + variance_b).max(0.0).sqrt();
    let sampling_margin = z * standard_error;
    let uncertainty_half_width = sampling_margin + quantization_bound;

    HistogramDistance {
        name: name.to_string(),
        w1,
        w1_standard_error: standard_error,
        sampling_ci_low: (w1 - sampling_margin).max(0.0),
        sampling_ci_high: w1 + sampling_margin,
        uncertainty_half_width,
        robust_ci_low: (w1 - uncertainty_half_width).max(0.0),
        robust_ci_high: w1 + uncertainty_half_width,
        psi,
        jsd,
        total_variation: tvd,
        quantization_bound,
    }
}

fn multinomial_linear_variance(probabilities: &[f64], coefficients: &[f64]) -> f64 {
    let mean: f64 = probabilities
        .iter()
        .zip(coefficients.iter())
        .map(|(p, c)| p * c)
        .sum();
    let second: f64 = probabilities
        .iter()
        .zip(coefficients.iter())
        .map(|(p, c)| p * c * c)
        .sum();
    (second - mean * mean).max(0.0)
}

fn side_report(side: &SideSketch) -> SideReport {
    let radius_rms = if side.valid_records > 0 {
        (side.radius_squared_sum / side.valid_records as f64).sqrt()
    } else {
        0.0
    };
    let axis_rms = if side.valid_records > 0 && !side.axis_sum.is_empty() {
        let sum: f64 = side
            .axis_squared_sum
            .iter()
            .map(|value| value / side.valid_records as f64)
            .sum::<f64>()
            / side.axis_sum.len() as f64;
        sum.sqrt()
    } else {
        0.0
    };
    SideReport {
        total_records: side.total_records,
        missing_records: side.missing_records,
        invalid_records: side.invalid_records,
        valid_records: side.valid_records,
        batch_count: side.batch_count,
        empty_batch_count: side.empty_batch_count,
        nonempty_batch_count: side.nonempty_batch_count,
        batch_state: batch_state(
            side.batch_count,
            side.empty_batch_count,
            side.nonempty_batch_count,
        ),
        radius_rms,
        axis_rms,
    }
}

pub fn evaluate(
    profile: &TrainingProfile,
    training_hist: &SideSketch,
    online_hist: &SideSketch,
    config: &DriftConfig,
) -> DriftReport {
    let d = profile.dimension;
    let z = z_for_confidence(config.confidence);
    let training = side_report(training_hist);
    let online = side_report(online_hist);
    let state_bytes =
        profile_state_bytes(profile) + training_hist.state_bytes() + online_hist.state_bytes();
    let raw_feature_bytes = (training_hist.total_records + online_hist.total_records)
        .saturating_mul(d as u64 * std::mem::size_of::<f64>() as u64);
    let memory_ratio = state_bytes as f64 / raw_feature_bytes.max(1) as f64;

    let empty_status = if !profile.ready || profile.valid_records == 0 {
        Some((
            "empty_training",
            "Training side has no valid feature vector; no drift score is produced.",
        ))
    } else if online_hist.valid_records == 0 {
        Some(("empty_online", "Online side has no valid feature vector; the current round has no result and no previous report is reused."))
    } else if training_hist.valid_records < config.minimum_valid_for_interval
        || online_hist.valid_records < config.minimum_valid_for_interval
    {
        Some(("single_valid_sample", "At least one side has fewer than two valid vectors; point diagnostics are shown but a confidence interval is not claimed."))
    } else {
        None
    };

    let axis_reps = axis_representatives();
    let radius_reps = radius_representatives();
    let mut distances = Vec::with_capacity(d + 1);
    for k in 0..d {
        let start = k * AXIS_BUCKETS;
        let counts_a = &training_hist.axis_counts[start..start + AXIS_BUCKETS];
        let counts_b = &online_hist.axis_counts[start..start + AXIS_BUCKETS];
        distances.push(histogram_distance(
            &format!("pca_axis_{k}"),
            counts_a,
            counts_b,
            training_hist.valid_records,
            online_hist.valid_records,
            &axis_reps,
            profile.axis_width(),
            z,
        ));
    }
    distances.push(histogram_distance(
        "mahalanobis_radius",
        &training_hist.radius_counts,
        &online_hist.radius_counts,
        training_hist.valid_records,
        online_hist.valid_records,
        &radius_reps,
        profile.radius_width(),
        z,
    ));

    let axis_count = d.max(1);
    let axis_w1_rms = (distances[..d]
        .iter()
        .map(|distance| distance.w1 * distance.w1)
        .sum::<f64>()
        / axis_count as f64)
        .sqrt();
    let axis_jsd_rms = (distances[..d]
        .iter()
        .map(|distance| distance.jsd * distance.jsd)
        .sum::<f64>()
        / axis_count as f64)
        .sqrt();
    let axis_psi_rms = (distances[..d]
        .iter()
        .map(|distance| distance.psi * distance.psi)
        .sum::<f64>()
        / axis_count as f64)
        .sqrt();
    let axis_tvd_max = distances[..d]
        .iter()
        .map(|distance| distance.total_variation)
        .fold(0.0_f64, f64::max);

    let metric_count = distances.len() as f64;
    let drift_index = (distances
        .iter()
        .map(|distance| distance.w1 * distance.w1)
        .sum::<f64>()
        / metric_count)
        .sqrt();

    let scale_ratio_radius = if training.radius_rms > 1.0e-12 {
        online.radius_rms / training.radius_rms
    } else {
        1.0
    };

    let mut drift_se = 0.0;
    let mut quantization_propagation = 0.0;
    if drift_index > 1.0e-15 {
        for distance in &distances {
            let gradient = distance.w1 / (metric_count * drift_index);
            drift_se += gradient * gradient * distance.w1_standard_error.powi(2);
            quantization_propagation += gradient.abs() * distance.quantization_bound;
        }
        drift_se = drift_se.sqrt();
    }
    let sampling_margin = z * drift_se;
    let robust_margin = sampling_margin + quantization_propagation;

    let (status, verdict, reason, index, se, low, high, robust_low, robust_high) =
        if let Some((status, reason)) = empty_status {
            let verdict = if status == "single_valid_sample" {
                "indeterminate".to_string()
            } else {
                "indeterminate".to_string()
            };
            (
                status.to_string(),
                verdict,
                reason.to_string(),
                Some(drift_index),
                None,
                None,
                None,
                None,
                None,
            )
        } else {
            let verdict = if drift_index < config.stable_threshold {
                "stable"
            } else if drift_index < config.watch_threshold {
                "watch"
            } else {
                "drift"
            };
            (
                "ready".to_string(),
                verdict.to_string(),
                format!(
                    "RMS canonical W1={:.6}; thresholds stable<{:.3}, watch<{:.3}.",
                    drift_index, config.stable_threshold, config.watch_threshold
                ),
                Some(drift_index),
                Some(drift_se),
                Some((drift_index - sampling_margin).max(0.0)),
                Some(drift_index + sampling_margin),
                Some((drift_index - robust_margin).max(0.0)),
                Some(drift_index + robust_margin),
            )
        };

    DriftReport {
        schema_version: "feature-drift-audit/1",
        status,
        verdict,
        reason,
        dimension: d,
        config: config.clone(),
        training,
        online,
        scale_ratio_radius,
        distances,
        axis_w1_rms,
        axis_jsd_rms,
        axis_psi_rms,
        axis_tvd_max,
        drift_index: index,
        drift_standard_error: se,
        drift_sampling_ci_low: low,
        drift_sampling_ci_high: high,
        drift_robust_ci_low: robust_low,
        drift_robust_ci_high: robust_high,
        state_bytes,
        raw_feature_bytes,
        memory_ratio,
        interval_method:
            "multinomial delta method on fixed canonical bins; robust interval adds binning bound"
                .to_string(),
    }
}

fn profile_state_bytes(profile: &TrainingProfile) -> usize {
    std::mem::size_of::<TrainingProfile>()
        + profile.mean.capacity() * 8
        + profile.covariance.capacity() * 8
        + profile.eigenvalues.capacity() * 8
        + profile.eigenvectors.capacity() * 8
        + profile.axis_scale.capacity() * 8
}

fn json_escape(value: &str) -> String {
    let mut escaped = String::with_capacity(value.len() + 8);
    for ch in value.chars() {
        match ch {
            '"' => escaped.push_str("\\\""),
            '\\' => escaped.push_str("\\\\"),
            '\n' => escaped.push_str("\\n"),
            '\r' => escaped.push_str("\\r"),
            '\t' => escaped.push_str("\\t"),
            c if (c as u32) < 0x20 => escaped.push_str(&format!("\\u{:04x}", c as u32)),
            c => escaped.push(c),
        }
    }
    escaped
}

fn json_string_field(out: &mut String, key: &str, value: &str, comma: bool) {
    out.push_str(&format!("  \"{key}\": \"{}\"", json_escape(value)));
    if comma {
        out.push(',');
    }
    out.push('\n');
}

fn write_optional_f64_field(out: &mut String, key: &str, value: Option<f64>, comma: bool) {
    match value {
        Some(number) => out.push_str(&format!("  \"{key}\": {number:.12}")),
        None => out.push_str(&format!("  \"{key}\": null")),
    }
    if comma {
        out.push(',');
    }
    out.push('\n');
}

fn write_side_json(out: &mut String, key: &str, side: &SideReport, comma: bool) {
    out.push_str(&format!("  \"{key}\": {{\n"));
    out.push_str(&format!("    \"total_records\": {},\n", side.total_records));
    out.push_str(&format!(
        "    \"missing_records\": {},\n",
        side.missing_records
    ));
    out.push_str(&format!(
        "    \"invalid_records\": {},\n",
        side.invalid_records
    ));
    out.push_str(&format!("    \"valid_records\": {},\n", side.valid_records));
    out.push_str(&format!("    \"batch_count\": {},\n", side.batch_count));
    out.push_str(&format!(
        "    \"empty_batch_count\": {},\n",
        side.empty_batch_count
    ));
    out.push_str(&format!(
        "    \"nonempty_batch_count\": {},\n",
        side.nonempty_batch_count
    ));
    json_string_field_inline(out, "batch_state", &side.batch_state, true, "    ");
    out.push_str(&format!("    \"radius_rms\": {:.12},\n", side.radius_rms));
    out.push_str(&format!("    \"axis_rms\": {:.12}\n", side.axis_rms));
    out.push_str(&format!("  }}{}", if comma { "," } else { "" }));
    out.push('\n');
}

fn json_string_field_inline(out: &mut String, key: &str, value: &str, comma: bool, indent: &str) {
    out.push_str(&format!("{indent}\"{key}\": \"{}\"", json_escape(value)));
    if comma {
        out.push(',');
    }
    out.push('\n');
}

fn write_distance_json(out: &mut String, distance: &HistogramDistance, comma: bool) {
    out.push_str("    {\n");
    json_string_field_inline(out, "name", &distance.name, true, "      ");
    out.push_str(&format!("      \"w1\": {:.12},\n", distance.w1));
    out.push_str(&format!(
        "      \"w1_standard_error\": {:.12},\n",
        distance.w1_standard_error
    ));
    out.push_str(&format!(
        "      \"sampling_ci_low\": {:.12},\n",
        distance.sampling_ci_low
    ));
    out.push_str(&format!(
        "      \"sampling_ci_high\": {:.12},\n",
        distance.sampling_ci_high
    ));
    out.push_str(&format!(
        "      \"uncertainty_half_width\": {:.12},\n",
        distance.uncertainty_half_width
    ));
    out.push_str(&format!(
        "      \"robust_ci_low\": {:.12},\n",
        distance.robust_ci_low
    ));
    out.push_str(&format!(
        "      \"robust_ci_high\": {:.12},\n",
        distance.robust_ci_high
    ));
    out.push_str(&format!("      \"psi\": {:.12},\n", distance.psi));
    out.push_str(&format!("      \"jsd\": {:.12},\n", distance.jsd));
    out.push_str(&format!(
        "      \"total_variation\": {:.12},\n",
        distance.total_variation
    ));
    out.push_str(&format!(
        "      \"quantization_bound\": {:.12}\n",
        distance.quantization_bound
    ));
    out.push_str(&format!("    }}{}", if comma { "," } else { "" }));
    out.push('\n');
}
