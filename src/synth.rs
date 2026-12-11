//! Deterministic stress data and independent exact sample references.

use crate::linalg::{apply_matrix, random_orthonormal};
use crate::rng::DeterministicRng;
use crate::sketch::Record;

pub type OwnedRows = Vec<Option<Vec<f64>>>;

#[derive(Clone, Debug)]
pub struct StressBundle {
    pub dimension: usize,
    pub stable_train: OwnedRows,
    pub stable_online: OwnedRows,
    pub drift_train: OwnedRows,
    pub drift_online: OwnedRows,
    pub rotation: Vec<f64>,
}

pub fn records(rows: &OwnedRows) -> Vec<Record<'_>> {
    rows.iter()
        .map(|row| match row {
            None => Record::Missing,
            Some(vector) => Record::Vector(vector.as_slice()),
        })
        .collect()
}

fn cluster_mean(cluster: bool, coordinate: usize) -> f64 {
    let patterns_a = [0.85, -0.55, 0.35, -0.25, 0.60, -0.70, 0.15, 0.45];
    let patterns_b = [-0.75, 0.90, -0.45, 0.65, -0.30, 0.55, -0.85, 0.20];
    let pattern = if cluster { patterns_b } else { patterns_a };
    pattern[coordinate % pattern.len()]
}

fn generate_side(seed: u64, n_base: usize, dimension: usize, drift: bool) -> OwnedRows {
    let mut rng = DeterministicRng::new(seed);
    let batch_count = 10usize;
    let batch_size = n_base / batch_count.max(1);
    let mut rows = OwnedRows::with_capacity(n_base * 9 / 8 + n_base / 12);

    for batch in 0..batch_count {
        let batch_scale = if !drift {
            1.0 + 0.16 * ((batch as f64 + 1.0) * 1.37).sin()
        } else {
            1.0 + 0.10 * ((batch as f64 + 2.0) * 1.11).sin()
        };
        let source_shift: Vec<f64> = (0..dimension)
            .map(|j| {
                if !drift {
                    0.10 * ((batch as f64 * 0.91 + j as f64) * 1.73).sin()
                } else {
                    0.05 * ((batch as f64 * 0.77 + j as f64) * 1.31).cos()
                }
            })
            .collect();
        let count = if batch + 1 == batch_count {
            n_base - batch_size * (batch_count - 1)
        } else {
            batch_size
        };

        for _ in 0..count {
            let cluster_probability = if drift { 0.34 } else { 0.62 };
            let cluster = rng.uniform() < cluster_probability;
            let noise_scale = if drift { 1.22 } else { 1.0 };
            let mut vector = Vec::with_capacity(dimension);
            for j in 0..dimension {
                let mut value =
                    cluster_mean(cluster, j) + rng.normal() * noise_scale + source_shift[j];
                if drift {
                    value += [1.25, -0.95, 0.65, 0.35, -0.55, 0.80, -0.40, 0.50][j % 8];
                    value *= 1.28;
                } else {
                    value *= batch_scale;
                }
                vector.push(value);
            }
            rows.push(Some(vector));
        }
    }

    let duplicate_count = n_base / 10;
    for _ in 0..duplicate_count {
        let index = (rng.next_u64() as usize) % rows.len().max(1);
        if let Some(row) = rows.get(index) {
            rows.push(row.clone());
        }
    }

    let missing_count = n_base / 12;
    for _ in 0..missing_count {
        rows.push(None);
    }

    let permutation = rng.permutation(rows.len());
    permutation
        .into_iter()
        .map(|index| rows[index].clone())
        .collect()
}

pub fn build_bundle(n_base: usize) -> StressBundle {
    let dimension = 8;
    let rotation = random_orthonormal(
        &mut DeterministicRng::new(0x52_4F_54_41_54_49_4F_4E),
        dimension,
    );
    StressBundle {
        dimension,
        stable_train: generate_side(0x50_4C_41_4E_45_2D_54_52, n_base, dimension, false),
        stable_online: generate_side(0x50_4C_41_4E_45_2D_4F_4E, n_base, dimension, false),
        drift_train: generate_side(0x44_52_49_46_54_2D_54_52, n_base, dimension, false),
        drift_online: generate_side(0x44_52_49_46_54_2D_4F_4E, n_base, dimension, true),
        rotation,
    }
}

pub fn transform_rows(
    rows: &OwnedRows,
    dimension: usize,
    rotation: Option<&[f64]>,
    scale: f64,
) -> OwnedRows {
    rows.iter()
        .map(|row| match row {
            None => None,
            Some(vector) => {
                let rotated = match rotation {
                    Some(matrix) => apply_matrix(matrix, vector, dimension),
                    None => vector.clone(),
                };
                Some(rotated.into_iter().map(|value| value * scale).collect())
            }
        })
        .collect()
}

pub fn permute_rows(rows: &OwnedRows, seed: u64) -> OwnedRows {
    let mut rng = DeterministicRng::new(seed);
    let permutation = rng.permutation(rows.len());
    permutation
        .into_iter()
        .map(|index| rows[index].clone())
        .collect()
}

/// Exact one-dimensional Wasserstein-1 distance between two empirical samples.
/// The algorithm is the sorted one-dimensional earth-mover transport.
pub fn exact_w1(mut a: Vec<f64>, mut b: Vec<f64>) -> f64 {
    a.retain(|value| value.is_finite());
    b.retain(|value| value.is_finite());
    if a.is_empty() || b.is_empty() {
        return f64::NAN;
    }
    a.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
    b.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));

    let mut ia = 0usize;
    let mut ib = 0usize;
    let mut weight_a = 1.0 / a.len() as f64;
    let mut weight_b = 1.0 / b.len() as f64;
    let mut cost = 0.0;

    while ia < a.len() && ib < b.len() {
        let moved = weight_a.min(weight_b);
        cost += moved * (a[ia] - b[ib]).abs();
        weight_a -= moved;
        weight_b -= moved;
        if weight_a <= 1.0e-18 {
            ia += 1;
            if ia < a.len() {
                weight_a = 1.0 / a.len() as f64;
            }
        }
        if weight_b <= 1.0e-18 {
            ib += 1;
            if ib < b.len() {
                weight_b = 1.0 / b.len() as f64;
            }
        }
    }
    cost
}

pub fn projected_values(
    profile: &crate::sketch::TrainingProfile,
    rows: &OwnedRows,
    axis: Option<usize>,
) -> Vec<f64> {
    let mut axes = vec![0.0; profile.dimension];
    rows.iter()
        .filter_map(|row| row.as_ref())
        .map(|vector| match axis {
            Some(k) => profile.standardized_axis(vector, k),
            None => {
                profile.project_radius(vector, &mut axes);
                axes[0..profile.dimension]
                    .iter()
                    .map(|x| x * x)
                    .sum::<f64>()
                    .sqrt()
            }
        })
        .collect()
}

/// Exact Euclidean energy distance between two vector samples.
/// Used as an independent rotation/scale invariant sanity reference.
pub fn pairwise_energy_distance(train: &[Vec<f64>], online: &[Vec<f64>]) -> f64 {
    fn mean_distance(a: &[Vec<f64>], b: &[Vec<f64>]) -> f64 {
        if a.is_empty() || b.is_empty() {
            return 0.0;
        }
        let mut sum = 0.0;
        for x in a {
            for y in b {
                let squared: f64 = x.iter().zip(y.iter()).map(|(u, v)| (u - v).powi(2)).sum();
                sum += squared.sqrt();
            }
        }
        sum / (a.len() * b.len()) as f64
    }
    2.0 * mean_distance(train, online) - mean_distance(train, train) - mean_distance(online, online)
}

pub fn valid_vectors(rows: &OwnedRows) -> Vec<Vec<f64>> {
    rows.iter().filter_map(|row| row.clone()).collect()
}
