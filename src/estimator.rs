use crate::config::{Focus, TailBudget};
use crate::joint::JointIndex;
use crate::rank::Rank;
use crate::report::{QuadrantReport, Report};
use crate::window::TailWindow;
use std::collections::HashSet;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecordOutcome {
    CompletePair,
    MissingOrUnrankable,
}

/// Streaming bivariate tail-dependence estimator.
///
/// The estimator never stores raw observations. Its marginal state consists of
/// tie-aware active tail rank groups, and its joint state consists of sparse
/// counts for rank-group pairs that remain active in the selected tails.
pub struct TailEstimator {
    budget: TailBudget,
    confidence: f64,
    focus: Focus,
    n: u64,
    records_seen: u64,
    missing_x: u64,
    missing_y: u64,
    invalid_x: u64,
    invalid_y: u64,
    x_upper: TailWindow,
    x_lower: TailWindow,
    y_upper: TailWindow,
    y_lower: TailWindow,
    joint: JointIndex,
}

impl TailEstimator {
    pub fn new(budget: TailBudget, confidence: f64) -> Result<Self, String> {
        if !confidence.is_finite() || confidence <= 0.0 || confidence >= 1.0 {
            return Err("confidence must be finite and in (0, 1)".into());
        }
        Ok(Self {
            budget,
            confidence,
            focus: Focus::Auto,
            n: 0,
            records_seen: 0,
            missing_x: 0,
            missing_y: 0,
            invalid_x: 0,
            invalid_y: 0,
            x_upper: TailWindow::upper(),
            x_lower: TailWindow::lower(),
            y_upper: TailWindow::upper(),
            y_lower: TailWindow::lower(),
            joint: JointIndex::new(),
        })
    }

    pub fn with_focus(mut self, focus: Focus) -> Self {
        self.focus = focus;
        self
    }

    pub fn budget(&self) -> TailBudget {
        self.budget
    }

    pub fn complete_pairs(&self) -> u64 {
        self.n
    }

    /// Add one optionally missing paired observation.
    ///
    /// `None` and NaN are counted as missing/unrankable and are never converted
    /// into an extreme-tail event.
    pub fn add_record(&mut self, x: Option<f64>, y: Option<f64>) -> RecordOutcome {
        self.records_seen += 1;

        let x_rank = match x {
            Some(value) if !value.is_nan() => Some(Rank::new(value)),
            Some(_) => {
                self.invalid_x += 1;
                None
            }
            None => {
                self.missing_x += 1;
                None
            }
        };

        let y_rank = match y {
            Some(value) if !value.is_nan() => Some(Rank::new(value)),
            Some(_) => {
                self.invalid_y += 1;
                None
            }
            None => {
                self.missing_y += 1;
                None
            }
        };

        let (x, y) = match (x_rank, y_rank) {
            (Some(x), Some(y)) => (x, y),
            _ => return RecordOutcome::MissingOrUnrankable,
        };

        self.n += 1;
        let retention = self.budget.count_value();

        let mut removed_x = self.x_upper.add(x, retention);
        removed_x.extend(self.x_lower.add(x, retention));
        for rank in removed_x {
            if !self.x_upper.contains(&rank) && !self.x_lower.contains(&rank) {
                self.joint.remove_x(rank);
            }
        }

        let mut removed_y = self.y_upper.add(y, retention);
        removed_y.extend(self.y_lower.add(y, retention));
        for rank in removed_y {
            if !self.y_upper.contains(&rank) && !self.y_lower.contains(&rank) {
                self.joint.remove_y(rank);
            }
        }

        let x_active = self.x_upper.contains(&x) || self.x_lower.contains(&x);
        let y_active = self.y_upper.contains(&y) || self.y_lower.contains(&y);
        if x_active && y_active {
            self.joint.add(x, y);
        }

        RecordOutcome::CompletePair
    }

    /// Add one complete numeric pair.
    pub fn add_pair(&mut self, x: f64, y: f64) -> RecordOutcome {
        self.add_record(Some(x), Some(y))
    }

    /// Add a persistent chunk or batch.
    pub fn add_pairs<I>(&mut self, pairs: I)
    where
        I: IntoIterator<Item = (f64, f64)>,
    {
        for (x, y) in pairs {
            self.add_pair(x, y);
        }
    }

    pub fn active_rank_levels(&self) -> usize {
        let mut x_levels = HashSet::new();
        x_levels.extend(self.x_upper.rank_keys());
        x_levels.extend(self.x_lower.rank_keys());

        let mut y_levels = HashSet::new();
        y_levels.extend(self.y_upper.rank_keys());
        y_levels.extend(self.y_lower.rank_keys());

        x_levels.len() + y_levels.len()
    }

    pub fn report(&self) -> Report {
        let target = self.budget.target(self.n) as u64;

        if self.n == 0 {
            let quadrants = vec![
                QuadrantReport::build("uu", "upper_upper", 0, 0, None, None, self.confidence),
                QuadrantReport::build("ll", "lower_lower", 0, 0, None, None, self.confidence),
                QuadrantReport::build("ul", "upper_lower", 0, 0, None, None, self.confidence),
                QuadrantReport::build("lu", "lower_upper", 0, 0, None, None, self.confidence),
            ];
            let (direction, primary) = crate::report::select_direction(&quadrants, self.focus);
            return Report {
                status: "empty",
                n: 0,
                records_seen: self.records_seen,
                missing_x: self.missing_x,
                missing_y: self.missing_y,
                invalid_x: self.invalid_x,
                invalid_y: self.invalid_y,
                budget: self.budget,
                target_rank_positions: target,
                confidence: self.confidence,
                focus: self.focus,
                direction,
                primary_quadrant: primary,
                distinct_x_rank_levels: 0,
                distinct_y_rank_levels: 0,
                active_rank_levels: 0,
                joint_rank_pairs: self.joint.pair_count(),
                quadrants,
            };
        }

        let target_usize = target as usize;
        let xu = self
            .x_upper
            .membership(target_usize, self.n)
            .expect("nonempty upper X membership");
        let xl = self
            .x_lower
            .membership(target_usize, self.n)
            .expect("nonempty lower X membership");
        let yu = self
            .y_upper
            .membership(target_usize, self.n)
            .expect("nonempty upper Y membership");
        let yl = self
            .y_lower
            .membership(target_usize, self.n)
            .expect("nonempty lower Y membership");

        let mut uu = 0_u64;
        let mut ll = 0_u64;
        let mut ul = 0_u64;
        let mut lu = 0_u64;

        for (x, y_map) in self.joint.forward() {
            for (y, count) in y_map {
                let x_upper = xu.selected.contains(x);
                let x_lower = xl.selected.contains(x);
                let y_upper = yu.selected.contains(y);
                let y_lower = yl.selected.contains(y);

                if x_upper && y_upper {
                    uu += count;
                }
                if x_lower && y_lower {
                    ll += count;
                }
                if x_upper && y_lower {
                    ul += count;
                }
                if x_lower && y_upper {
                    lu += count;
                }
            }
        }

        let quadrants = vec![
            QuadrantReport::build(
                "uu",
                "upper_upper",
                uu,
                self.n,
                Some(&xu),
                Some(&yu),
                self.confidence,
            ),
            QuadrantReport::build(
                "ll",
                "lower_lower",
                ll,
                self.n,
                Some(&xl),
                Some(&yl),
                self.confidence,
            ),
            QuadrantReport::build(
                "ul",
                "upper_lower",
                ul,
                self.n,
                Some(&xu),
                Some(&yl),
                self.confidence,
            ),
            QuadrantReport::build(
                "lu",
                "lower_upper",
                lu,
                self.n,
                Some(&xl),
                Some(&yu),
                self.confidence,
            ),
        ];

        let mut x_levels = HashSet::new();
        x_levels.extend(self.x_upper.rank_keys());
        x_levels.extend(self.x_lower.rank_keys());
        let mut y_levels = HashSet::new();
        y_levels.extend(self.y_upper.rank_keys());
        y_levels.extend(self.y_lower.rank_keys());

        let (direction, primary) = crate::report::select_direction(&quadrants, self.focus);
        Report {
            status: "ok",
            n: self.n,
            records_seen: self.records_seen,
            missing_x: self.missing_x,
            missing_y: self.missing_y,
            invalid_x: self.invalid_x,
            invalid_y: self.invalid_y,
            budget: self.budget,
            target_rank_positions: target,
            confidence: self.confidence,
            focus: self.focus,
            direction,
            primary_quadrant: primary,
            distinct_x_rank_levels: x_levels.len(),
            distinct_y_rank_levels: y_levels.len(),
            active_rank_levels: x_levels.len() + y_levels.len(),
            joint_rank_pairs: self.joint.pair_count(),
            quadrants,
        }
    }
}

impl Default for TailEstimator {
    fn default() -> Self {
        TailEstimator::new(TailBudget::default(), 0.95).expect("default configuration is valid")
    }
}
