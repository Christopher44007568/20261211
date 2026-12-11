//! # feature-drift-audit
//!
//! Deterministic streaming assessment for training versus online feature
//! distributions. The primary canonical coordinates are PCA axes fitted from
//! the training covariance and the regularized Mahalanobis radius. Histogram
//! Wasserstein distances are invariant to a common orthogonal rotation and a
//! common positive or negative scale because the frame is refitted from the
//! transformed training side and all coordinates are normalized by training
//! eigenvalues.

pub mod acceptance;
pub mod benchmark;
pub mod csv_io;
pub mod linalg;
pub mod metric;
pub mod pipeline;
pub mod rng;
pub mod sketch;
pub mod synth;

pub use metric::{evaluate, DriftConfig, DriftReport, HistogramDistance};
pub use pipeline::{evaluate_online_batches, evaluate_rows, fit_training, FittedEvaluation};
pub use sketch::{
    Record, SideSketch, TrainingAccumulator, TrainingProfile, AXIS_BINS, AXIS_BUCKETS, RADIUS_BINS,
    RADIUS_BUCKETS,
};
