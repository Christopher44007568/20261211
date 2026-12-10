use std::fmt;

/// Explicit tail budget measured in extreme rank positions.
///
/// A budget of `k` selects `k` extreme rank positions. Ties crossing the
/// cutoff are included as one complete rank group, so duplicate ranks are
/// never split. A probability budget is converted to `k = ceil(q * n)` when
/// the complete sample size is known.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TailBudget {
    count: usize,
}

impl Default for TailBudget {
    fn default() -> Self {
        Self { count: 100 }
    }
}

impl TailBudget {
    pub fn count(k: usize) -> Result<Self, String> {
        if k == 0 {
            return Err("tail count must be at least 1".into());
        }
        Ok(Self { count: k })
    }

    pub fn probability(q: f64, complete_n: u64) -> Result<Self, String> {
        if !q.is_finite() || q <= 0.0 || q > 1.0 {
            return Err("tail probability must be finite and in (0, 1]".into());
        }
        let k = (q * complete_n as f64).ceil() as u64;
        Self::count(k.max(1) as usize)
    }

    /// Number of rank positions requested by the final report.
    pub fn target(self, n: u64) -> usize {
        let _ = n;
        self.count
    }

    pub fn count_value(self) -> usize {
        self.count
    }

    pub fn kind(self) -> &'static str {
        "count"
    }

    pub fn value(self) -> f64 {
        self.count as f64
    }
}

impl fmt::Display for TailBudget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "count={}", self.count)
    }
}

/// Which tail orientation the top-level `direction` field emphasizes.
/// All four joint quadrants are always computed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Focus {
    Auto,
    Upper,
    Lower,
    Cross,
}

impl Focus {
    pub fn parse(text: &str) -> Result<Self, String> {
        match text.to_ascii_lowercase().as_str() {
            "auto" | "all" | "both" => Ok(Focus::Auto),
            "upper" | "upper_upper" | "uu" => Ok(Focus::Upper),
            "lower" | "lower_lower" | "ll" => Ok(Focus::Lower),
            "cross" | "upper_lower" | "lower_upper" | "ul" | "lu" => Ok(Focus::Cross),
            other => Err(format!("unknown focus/direction: {other}")),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Focus::Auto => "auto",
            Focus::Upper => "upper_upper",
            Focus::Lower => "lower_lower",
            Focus::Cross => "cross",
        }
    }
}
