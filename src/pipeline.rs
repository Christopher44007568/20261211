//! Convenience pipeline connecting training accumulation, profile fitting,
//! histogram accumulation, and report evaluation.

use crate::metric::{evaluate, DriftConfig, DriftReport};
use crate::sketch::{histogram_side, SideSketch, TrainingAccumulator, TrainingProfile};
use crate::synth::{records, OwnedRows};

pub fn evaluate_rows(
    dimension: usize,
    train: &OwnedRows,
    online: &OwnedRows,
    config: &DriftConfig,
) -> DriftReport {
    let train_records = records(train);
    let mut accumulator = TrainingAccumulator::new(dimension).expect("dimension is positive");
    accumulator.add_batch(&train_records);
    let profile = accumulator.finish();
    let train_hist = histogram_side(&profile, &train_records);

    let online_records = records(online);
    let mut online_hist = SideSketch::new(&profile);
    online_hist.add_batch(&profile, &online_records);

    evaluate(&profile, &train_hist, &online_hist, config)
}

pub struct FittedEvaluation {
    pub profile: TrainingProfile,
    pub training_hist: SideSketch,
}

pub fn fit_training(dimension: usize, train_batches: &[OwnedRows]) -> FittedEvaluation {
    let mut accumulator = TrainingAccumulator::new(dimension).expect("dimension is positive");
    for batch in train_batches {
        let batch_records = records(batch);
        accumulator.add_batch(&batch_records);
    }
    let profile = accumulator.finish();
    let mut training_hist = SideSketch::new(&profile);
    for batch in train_batches {
        let batch_records = records(batch);
        training_hist.add_batch(&profile, &batch_records);
    }
    FittedEvaluation {
        profile,
        training_hist,
    }
}

pub fn evaluate_online_batches(
    fitted: &FittedEvaluation,
    online_batches: &[OwnedRows],
    config: &DriftConfig,
) -> DriftReport {
    let mut online_hist = SideSketch::new(&fitted.profile);
    for batch in online_batches {
        let batch_records = records(batch);
        online_hist.add_batch(&fitted.profile, &batch_records);
    }
    evaluate(&fitted.profile, &fitted.training_hist, &online_hist, config)
}
