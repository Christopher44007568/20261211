//! Deterministic throughput and fixed-state memory benchmark.

use crate::rng::DeterministicRng;
use crate::sketch::{SideSketch, TrainingAccumulator};
use std::time::Instant;

#[derive(Clone, Debug)]
pub struct BenchmarkRound {
    pub round: usize,
    pub records: u64,
    pub dimension: usize,
    pub elapsed_seconds: f64,
    pub records_per_second: f64,
    pub scalar_features_per_second: f64,
    pub state_bytes: usize,
    pub raw_feature_bytes: u64,
    pub memory_ratio: f64,
    pub peak_rss_kb: u64,
}

#[derive(Clone, Debug)]
pub struct BenchmarkReport {
    pub gate_records_per_second: f64,
    pub rounds: Vec<BenchmarkRound>,
    pub median_records_per_second: f64,
    pub min_records_per_second: f64,
    pub memory_gate_ratio: f64,
    pub memory_passed: bool,
    pub throughput_passed: bool,
    pub passed: bool,
}

fn peak_rss_kb() -> u64 {
    if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("VmHWM:") {
                let number = rest.trim().split_whitespace().next().unwrap_or("0");
                return number.parse().unwrap_or(0);
            }
        }
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("VmRSS:") {
                let number = rest.trim().split_whitespace().next().unwrap_or("0");
                return number.parse().unwrap_or(0);
            }
        }
    }
    0
}

fn build_profile(dimension: usize) -> crate::sketch::TrainingProfile {
    let mut accumulator = TrainingAccumulator::new(dimension).expect("dimension positive");
    let mut rng = DeterministicRng::new(0xBE_57_00_66);
    for _ in 0..100_000 {
        let mut x = vec![0.0; dimension];
        for (j, value) in x.iter_mut().enumerate() {
            *value = rng.normal() + 0.05 * (j as f64);
        }
        accumulator.add_vector(&x);
    }
    accumulator.finish()
}

pub fn run_benchmark(records: u64, dimension: usize, round_count: usize) -> BenchmarkReport {
    let profile = build_profile(dimension);
    let gate = 1_000_000.0_f64;
    let mut rounds = Vec::with_capacity(round_count);

    for round in 1..=round_count {
        let mut sketch = SideSketch::new(&profile);
        let mut rng = DeterministicRng::new(0x1234_5678_9ABC_DEF0 ^ (round as u64));
        let mut checksum = 0.0;
        let mut x = vec![0.0; dimension];

        let started = Instant::now();
        for _ in 0..records {
            for (j, value) in x.iter_mut().enumerate() {
                *value = rng.uniform() * 4.0 - 2.0 + 0.01 * (j as f64);
            }
            sketch.add_vector(&profile, &x);
            checksum += x[0];
        }
        let elapsed = started.elapsed().as_secs_f64();

        // Prevent the optimizer from removing the measured update path.
        std::hint::black_box(sketch.valid_records);
        std::hint::black_box(checksum);

        let rps = records as f64 / elapsed;
        let scalar_rps = rps * dimension as f64;
        let raw_bytes = records.saturating_mul(dimension as u64 * 8);
        let state_bytes = profile_state_bytes(&profile) + sketch.state_bytes();
        let memory_ratio = state_bytes as f64 / raw_bytes.max(1) as f64;
        rounds.push(BenchmarkRound {
            round,
            records,
            dimension,
            elapsed_seconds: elapsed,
            records_per_second: rps,
            scalar_features_per_second: scalar_rps,
            state_bytes,
            raw_feature_bytes: raw_bytes,
            memory_ratio,
            peak_rss_kb: peak_rss_kb(),
        });
    }

    let mut rates: Vec<f64> = rounds
        .iter()
        .map(|round| round.records_per_second)
        .collect();
    rates.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let median = rates[rates.len() / 2];
    let min = rates.first().copied().unwrap_or(0.0);
    let memory_passed = rounds.iter().all(|round| round.memory_ratio < 0.25);
    let throughput_passed = median >= gate && min >= gate * 0.9;
    BenchmarkReport {
        gate_records_per_second: gate,
        rounds,
        median_records_per_second: median,
        min_records_per_second: min,
        memory_gate_ratio: 0.25,
        memory_passed,
        throughput_passed,
        passed: memory_passed && throughput_passed,
    }
}

fn profile_state_bytes(profile: &crate::sketch::TrainingProfile) -> usize {
    std::mem::size_of::<crate::sketch::TrainingProfile>()
        + profile.mean.capacity() * 8
        + profile.covariance.capacity() * 8
        + profile.eigenvalues.capacity() * 8
        + profile.eigenvectors.capacity() * 8
        + profile.axis_scale.capacity() * 8
}

impl BenchmarkReport {
    pub fn to_json(&self) -> String {
        let mut out = String::new();
        out.push_str("{\n");
        out.push_str(&format!(
            "  \"gate_records_per_second\": {:.3},\n",
            self.gate_records_per_second
        ));
        out.push_str(&format!(
            "  \"memory_gate_ratio\": {:.3},\n",
            self.memory_gate_ratio
        ));
        out.push_str(&format!("  \"memory_passed\": {},\n", self.memory_passed));
        out.push_str(&format!(
            "  \"throughput_passed\": {},\n",
            self.throughput_passed
        ));
        out.push_str(&format!(
            "  \"median_records_per_second\": {:.3},\n",
            self.median_records_per_second
        ));
        out.push_str(&format!(
            "  \"min_records_per_second\": {:.3},\n",
            self.min_records_per_second
        ));
        out.push_str("  \"rounds\": [\n");
        for (index, round) in self.rounds.iter().enumerate() {
            out.push_str("    {\n");
            out.push_str(&format!("      \"round\": {},\n", round.round));
            out.push_str(&format!("      \"records\": {},\n", round.records));
            out.push_str(&format!("      \"dimension\": {},\n", round.dimension));
            out.push_str(&format!(
                "      \"elapsed_seconds\": {:.9},\n",
                round.elapsed_seconds
            ));
            out.push_str(&format!(
                "      \"records_per_second\": {:.3},\n",
                round.records_per_second
            ));
            out.push_str(&format!(
                "      \"scalar_features_per_second\": {:.3},\n",
                round.scalar_features_per_second
            ));
            out.push_str(&format!("      \"state_bytes\": {},\n", round.state_bytes));
            out.push_str(&format!(
                "      \"raw_feature_bytes\": {},\n",
                round.raw_feature_bytes
            ));
            out.push_str(&format!(
                "      \"memory_ratio\": {:.12},\n",
                round.memory_ratio
            ));
            out.push_str(&format!("      \"peak_rss_kb\": {},\n", round.peak_rss_kb));
            out.push_str(&format!(
                "      \"memory_ratio_below_25pct\": {}\n",
                round.memory_ratio < 0.25
            ));
            out.push_str(&format!(
                "    }}{}",
                if index + 1 < self.rounds.len() {
                    ","
                } else {
                    ""
                }
            ));
            out.push('\n');
        }
        out.push_str("  ],\n");
        out.push_str(&format!("  \"passed\": {}\n", self.passed));
        out.push_str("}\n");
        out
    }

    pub fn write_json_file(&self, path: &std::path::Path) -> std::io::Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(path, self.to_json())
    }
}
