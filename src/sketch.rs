//! Fixed-size streaming summaries for one feature side.
//!
//! The expensive part of the assessment uses a PCA frame fitted once from the
//! training covariance. Every online vector is projected into that frame and
//! placed into fixed-width bins. The state size is `O(d^2 + d * K)`, never
//! `O(number_of_samples)`.

use crate::linalg::symmetric_eigen;

pub const AXIS_BINS: usize = 512;
pub const AXIS_HALF_WIDTH: f64 = 8.0;
pub const AXIS_BUCKETS: usize = AXIS_BINS + 2;

pub const RADIUS_BINS: usize = 256;
pub const RADIUS_MAX: f64 = 12.0;
pub const RADIUS_BUCKETS: usize = RADIUS_BINS + 1;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Record<'a> {
    Missing,
    Vector(&'a [f64]),
}

#[derive(Clone, Debug)]
pub struct TrainingProfile {
    pub dimension: usize,
    pub total_records: u64,
    pub missing_records: u64,
    pub invalid_records: u64,
    pub valid_records: u64,
    pub batch_count: u64,
    pub empty_batch_count: u64,
    pub nonempty_batch_count: u64,
    pub mean: Vec<f64>,
    pub covariance: Vec<f64>,
    pub eigenvalues: Vec<f64>,
    pub eigenvectors: Vec<f64>,
    pub axis_scale: Vec<f64>,
    pub rms_scale: f64,
    pub ready: bool,
    pub constant_reference: bool,
}

impl TrainingProfile {
    pub fn axis_width(&self) -> f64 {
        2.0 * AXIS_HALF_WIDTH / AXIS_BINS as f64
    }

    pub fn radius_width(&self) -> f64 {
        RADIUS_MAX / RADIUS_BINS as f64
    }

    /// Project a centered vector onto PCA axis `k` and divide by its regularized
    /// training standard deviation.
    pub fn standardized_axis(&self, x: &[f64], k: usize) -> f64 {
        let mut centered = 0.0;
        for i in 0..self.dimension {
            centered += self.eigenvectors[i * self.dimension + k] * (x[i] - self.mean[i]);
        }
        centered / self.axis_scale[k]
    }

    pub fn project_radius(&self, x: &[f64], axes: &mut [f64]) -> f64 {
        let mut squared = 0.0;
        for k in 0..self.dimension {
            let value = self.standardized_axis(x, k);
            axes[k] = value;
            squared += value * value;
        }
        squared.sqrt()
    }
}

#[derive(Clone, Debug, Default)]
pub struct TrainingAccumulator {
    dimension: usize,
    total_records: u64,
    missing_records: u64,
    invalid_records: u64,
    valid_records: u64,
    batch_count: u64,
    empty_batch_count: u64,
    nonempty_batch_count: u64,
    mean: Vec<f64>,
    centered_outer_sum: Vec<f64>,
    old_delta: Vec<f64>,
    new_centered: Vec<f64>,
}

impl TrainingAccumulator {
    pub fn new(dimension: usize) -> Result<Self, String> {
        if dimension == 0 {
            return Err("feature dimension must be positive".into());
        }
        Ok(Self {
            dimension,
            mean: vec![0.0; dimension],
            centered_outer_sum: vec![0.0; dimension * dimension],
            old_delta: vec![0.0; dimension],
            new_centered: vec![0.0; dimension],
            ..Self::default()
        })
    }

    pub fn add_batch(&mut self, batch: &[Record<'_>]) {
        self.batch_count += 1;
        if batch.is_empty() {
            self.empty_batch_count += 1;
        } else {
            self.nonempty_batch_count += 1;
        }
        for record in batch {
            self.add_record(*record);
        }
    }

    pub fn add_missing(&mut self) {
        self.total_records += 1;
        self.missing_records += 1;
    }

    pub fn add_vector(&mut self, x: &[f64]) {
        self.total_records += 1;
        if x.len() != self.dimension || x.iter().any(|value| !value.is_finite()) {
            self.invalid_records += 1;
            return;
        }
        self.update_valid(x);
    }

    pub fn add_record(&mut self, record: Record<'_>) {
        match record {
            Record::Missing => self.add_missing(),
            Record::Vector(x) => self.add_vector(x),
        }
    }

    fn update_valid(&mut self, x: &[f64]) {
        let next_n = self.valid_records + 1;
        let n = next_n as f64;

        for i in 0..self.dimension {
            self.old_delta[i] = x[i] - self.mean[i];
            self.mean[i] += self.old_delta[i] / n;
            self.new_centered[i] = x[i] - self.mean[i];
        }

        for i in 0..self.dimension {
            for j in 0..self.dimension {
                self.centered_outer_sum[i * self.dimension + j] +=
                    self.old_delta[i] * self.new_centered[j];
            }
        }
        self.valid_records = next_n;
    }

    pub fn finish(&self) -> TrainingProfile {
        let d = self.dimension;
        if self.valid_records == 0 {
            return TrainingProfile {
                dimension: d,
                total_records: self.total_records,
                missing_records: self.missing_records,
                invalid_records: self.invalid_records,
                valid_records: 0,
                batch_count: self.batch_count,
                empty_batch_count: self.empty_batch_count,
                nonempty_batch_count: self.nonempty_batch_count,
                mean: self.mean.clone(),
                covariance: vec![0.0; d * d],
                eigenvalues: vec![0.0; d],
                eigenvectors: identity_matrix(d),
                axis_scale: vec![1.0; d],
                rms_scale: 0.0,
                ready: false,
                constant_reference: true,
            };
        }

        let n = self.valid_records as f64;
        let covariance: Vec<f64> = self
            .centered_outer_sum
            .iter()
            .map(|value| value / n)
            .collect();
        let (eigenvalues, eigenvectors) = symmetric_eigen(&covariance, d);
        let trace: f64 = (0..d).map(|i| covariance[i * d + i]).sum();
        let rms_scale = (trace / d as f64).max(0.0).sqrt();
        let lambda_max = eigenvalues.first().copied().unwrap_or(0.0).max(0.0);
        let regularization = 1.0e-14 * lambda_max;
        let constant_reference = lambda_max <= 1.0e-280 && rms_scale <= 1.0e-140;
        let axis_scale: Vec<f64> = eigenvalues
            .iter()
            .map(|lambda| {
                let regularized = lambda.max(0.0).max(regularization);
                if regularized > 0.0 && regularized.is_finite() {
                    regularized.sqrt()
                } else {
                    1.0
                }
            })
            .collect();

        TrainingProfile {
            dimension: d,
            total_records: self.total_records,
            missing_records: self.missing_records,
            invalid_records: self.invalid_records,
            valid_records: self.valid_records,
            batch_count: self.batch_count,
            empty_batch_count: self.empty_batch_count,
            nonempty_batch_count: self.nonempty_batch_count,
            mean: self.mean.clone(),
            covariance,
            eigenvalues,
            eigenvectors,
            axis_scale,
            rms_scale,
            ready: true,
            constant_reference,
        }
    }
}

fn identity_matrix(d: usize) -> Vec<f64> {
    let mut matrix = vec![0.0; d * d];
    for i in 0..d {
        matrix[i * d + i] = 1.0;
    }
    matrix
}

#[derive(Clone, Debug)]
pub struct SideSketch {
    pub total_records: u64,
    pub missing_records: u64,
    pub invalid_records: u64,
    pub valid_records: u64,
    pub batch_count: u64,
    pub empty_batch_count: u64,
    pub nonempty_batch_count: u64,
    pub axis_counts: Vec<u64>,
    pub radius_counts: Vec<u64>,
    pub axis_sum: Vec<f64>,
    pub axis_squared_sum: Vec<f64>,
    pub radius_sum: f64,
    pub radius_squared_sum: f64,
    scratch: Vec<f64>,
    axes_scratch: Vec<f64>,
}

impl SideSketch {
    pub fn new(profile: &TrainingProfile) -> Self {
        let d = profile.dimension;
        Self {
            total_records: 0,
            missing_records: 0,
            invalid_records: 0,
            valid_records: 0,
            batch_count: 0,
            empty_batch_count: 0,
            nonempty_batch_count: 0,
            axis_counts: vec![0; d * AXIS_BUCKETS],
            radius_counts: vec![0; RADIUS_BUCKETS],
            axis_sum: vec![0.0; d],
            axis_squared_sum: vec![0.0; d],
            radius_sum: 0.0,
            radius_squared_sum: 0.0,
            scratch: vec![0.0; d],
            axes_scratch: vec![0.0; d],
        }
    }

    pub fn add_batch(&mut self, profile: &TrainingProfile, batch: &[Record<'_>]) {
        self.batch_count += 1;
        if batch.is_empty() {
            self.empty_batch_count += 1;
        } else {
            self.nonempty_batch_count += 1;
        }
        for record in batch {
            self.add_record(profile, *record);
        }
    }

    pub fn add_missing(&mut self) {
        self.total_records += 1;
        self.missing_records += 1;
    }

    pub fn add_record(&mut self, profile: &TrainingProfile, record: Record<'_>) {
        match record {
            Record::Missing => self.add_missing(),
            Record::Vector(x) => self.add_vector(profile, x),
        }
    }

    pub fn add_vector(&mut self, profile: &TrainingProfile, x: &[f64]) {
        self.total_records += 1;
        if x.len() != profile.dimension || x.iter().any(|value| !value.is_finite()) {
            self.invalid_records += 1;
            return;
        }
        self.add_valid_vector(profile, x);
    }

    fn add_valid_vector(&mut self, profile: &TrainingProfile, x: &[f64]) {
        let d = profile.dimension;
        for i in 0..d {
            self.scratch[i] = x[i] - profile.mean[i];
        }

        let mut radius_squared = 0.0;
        for k in 0..d {
            let mut projection = 0.0;
            for i in 0..d {
                projection += profile.eigenvectors[i * d + k] * self.scratch[i];
            }
            let standardized = projection / profile.axis_scale[k];
            self.axes_scratch[k] = standardized;
            radius_squared += standardized * standardized;

            self.axis_sum[k] += standardized;
            self.axis_squared_sum[k] += standardized * standardized;
            let bucket = axis_bucket(standardized, profile.axis_width());
            self.axis_counts[k * AXIS_BUCKETS + bucket] += 1;
        }

        let radius = radius_squared.sqrt();
        self.radius_sum += radius;
        self.radius_squared_sum += radius * radius;
        let bucket = radius_bucket(radius, profile.radius_width());
        self.radius_counts[bucket] += 1;
        self.valid_records += 1;
    }

    /// Approximate process state size in bytes, including fixed histogram arrays.
    pub fn state_bytes(&self) -> usize {
        std::mem::size_of_val(self)
            + self.axis_counts.capacity() * std::mem::size_of::<u64>()
            + self.radius_counts.capacity() * std::mem::size_of::<u64>()
            + self.axis_sum.capacity() * std::mem::size_of::<f64>()
            + self.axis_squared_sum.capacity() * std::mem::size_of::<f64>()
            + self.scratch.capacity() * std::mem::size_of::<f64>()
            + self.axes_scratch.capacity() * std::mem::size_of::<f64>()
    }
}

fn axis_bucket(value: f64, width: f64) -> usize {
    if !value.is_finite() || value < -AXIS_HALF_WIDTH {
        return 0;
    }
    if value >= AXIS_HALF_WIDTH {
        return AXIS_BINS + 1;
    }
    let position = (value + AXIS_HALF_WIDTH) / width;
    let bin = position.floor() as usize;
    1 + bin.min(AXIS_BINS - 1)
}

fn radius_bucket(value: f64, width: f64) -> usize {
    if !value.is_finite() || value >= RADIUS_MAX {
        return RADIUS_BINS;
    }
    let bin = (value / width).floor() as usize;
    bin.min(RADIUS_BINS - 1)
}

/// Build a training-side histogram set by replaying already retained input
/// records through the fitted profile. The component itself does not retain
/// those records after the call.
pub fn histogram_side(profile: &TrainingProfile, records: &[Record<'_>]) -> SideSketch {
    let mut side = SideSketch::new(profile);
    side.add_batch(profile, records);
    side
}
