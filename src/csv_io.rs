//! Minimal numeric CSV input for the command-line scorer.
//!
//! Each data row contains exactly `dimension` comma-separated finite numbers.
//! A whole row equal to `missing`, `null`, `none`, `na`, or `n/a` is treated as
//! one missing vector. The first non-empty line may be a header.

use crate::metric::{evaluate, DriftConfig, DriftReport};
use crate::sketch::{SideSketch, TrainingAccumulator, TrainingProfile};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

#[derive(Clone, Debug)]
enum RowKind {
    Missing,
    Valid(Vec<f64>),
    Invalid,
}

fn is_header(line: &str, dimension: usize) -> bool {
    let trimmed = line.trim();
    let fields: Vec<&str> = trimmed.split(',').map(str::trim).collect();
    if fields.len() == dimension && fields.iter().all(|field| field.parse::<f64>().is_ok()) {
        return false;
    }
    fields.iter().any(|field| {
        field
            .chars()
            .any(|character| character.is_ascii_alphabetic())
    })
}

fn classify_row(line: &str, dimension: usize) -> RowKind {
    let trimmed = line.trim();
    let lower = trimmed.to_ascii_lowercase();
    if matches!(
        lower.as_str(),
        "missing" | "null" | "none" | "na" | "n/a" | "<missing>"
    ) {
        return RowKind::Missing;
    }

    let fields: Vec<&str> = trimmed.split(',').map(str::trim).collect();
    if fields.len() == dimension {
        let mut values = Vec::with_capacity(dimension);
        let mut valid = true;
        for field in fields {
            match field.parse::<f64>() {
                Ok(value) => values.push(value),
                Err(_) => {
                    valid = false;
                    break;
                }
            }
        }
        if valid {
            return RowKind::Valid(values);
        }
    }
    RowKind::Invalid
}

fn read_lines(path: &Path) -> std::io::Result<impl Iterator<Item = std::io::Result<String>>> {
    let file = File::open(path)?;
    Ok(BufReader::new(file).lines())
}

fn fit_training_profile(path: &Path, dimension: usize) -> std::io::Result<TrainingProfile> {
    let mut accumulator = TrainingAccumulator::new(dimension)
        .map_err(|message| std::io::Error::new(std::io::ErrorKind::InvalidInput, message))?;
    let mut first_line = true;

    for line in read_lines(path)? {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        if first_line {
            first_line = false;
            if is_header(&line, dimension) {
                continue;
            }
        }
        match classify_row(&line, dimension) {
            RowKind::Missing => accumulator.add_missing(),
            RowKind::Valid(values) => accumulator.add_vector(&values),
            RowKind::Invalid => accumulator.add_vector(&[]),
        }
    }
    Ok(accumulator.finish())
}

fn build_training_histogram(path: &Path, profile: &TrainingProfile) -> std::io::Result<SideSketch> {
    let mut sketch = SideSketch::new(profile);
    let mut first_line = true;

    for line in read_lines(path)? {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        if first_line {
            first_line = false;
            if is_header(&line, profile.dimension) {
                continue;
            }
        }
        match classify_row(&line, profile.dimension) {
            RowKind::Missing => sketch.add_missing(),
            RowKind::Valid(values) => sketch.add_vector(profile, &values),
            RowKind::Invalid => sketch.add_vector(profile, &[]),
        }
    }
    Ok(sketch)
}

fn build_online_histogram(path: &Path, profile: &TrainingProfile) -> std::io::Result<SideSketch> {
    let mut sketch = SideSketch::new(profile);
    let mut first_line = true;

    for line in read_lines(path)? {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        if first_line {
            first_line = false;
            if is_header(&line, profile.dimension) {
                continue;
            }
        }
        match classify_row(&line, profile.dimension) {
            RowKind::Missing => sketch.add_missing(),
            RowKind::Valid(values) => sketch.add_vector(profile, &values),
            RowKind::Invalid => sketch.add_vector(profile, &[]),
        }
    }
    Ok(sketch)
}

pub fn score_csv(
    train_path: &Path,
    online_path: &Path,
    dimension: usize,
    config: &DriftConfig,
) -> std::io::Result<DriftReport> {
    let profile = fit_training_profile(train_path, dimension)?;
    let training_hist = build_training_histogram(train_path, &profile)?;
    let online_hist = build_online_histogram(online_path, &profile)?;
    Ok(evaluate(&profile, &training_hist, &online_hist, config))
}
