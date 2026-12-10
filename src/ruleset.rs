//! Batch compilation and evaluation of numbered rules.
//!
//! A [`RuleSet`] owns one compiled rule per pattern index. Every analysis
//! call builds its state from scratch, so results for rule `i` on sample `s`
//! are identical whether computed alone, in a batch, before or after an
//! errored rule, or interleaved with other samples.

use crate::rule::{MatchResult, WildcardRule};
use crate::token::RuleError;

/// An ordered set of compiled rules. Slot `i` always corresponds to
/// pattern `i`, even when that pattern failed to compile.
#[derive(Debug, Clone)]
pub struct RuleSet {
    rules: Vec<Result<WildcardRule, RuleError>>,
}

impl RuleSet {
    /// Compile every pattern independently. A failure at index `i` is stored
    /// in slot `i` and never aborts or contaminates the remaining rules.
    pub fn compile<I, P>(patterns: I) -> Self
    where
        I: IntoIterator<Item = P>,
        P: AsRef<[u8]>,
    {
        let rules = patterns
            .into_iter()
            .map(|p| WildcardRule::compile(p.as_ref()))
            .collect();
        RuleSet { rules }
    }

    /// Number of rule slots, including slots holding a compile error.
    pub fn rule_count(&self) -> usize {
        self.rules.len()
    }

    /// The compile error stored at `index`, if any.
    pub fn rule_error(&self, index: usize) -> Option<&RuleError> {
        self.rules.get(index).and_then(|r| r.as_ref().err())
    }

    /// Total heap bytes owned by all successfully compiled rules.
    pub fn total_memory_bytes(&self) -> usize {
        self.rules
            .iter()
            .filter_map(|r| r.as_ref().ok())
            .map(|r| r.memory_bytes())
            .sum()
    }

    /// Analyze one sample with one rule. The result depends only on the
    /// pattern and sample bytes, never on previous calls.
    pub fn analyze(&self, index: usize, sample: &[u8]) -> Result<MatchResult, RuleError> {
        match self.rules.get(index) {
            None => Err(RuleError::RuleIndexOutOfBounds { index }),
            Some(Err(e)) => Err(e.clone()),
            Some(Ok(rule)) => Ok(rule.analyze(sample)),
        }
    }

    /// Analyze one sample with every rule, in rule order.
    pub fn analyze_sample(&self, sample: &[u8]) -> Vec<Result<MatchResult, RuleError>> {
        (0..self.rules.len())
            .map(|i| self.analyze(i, sample))
            .collect()
    }

    /// Analyze many samples. `result[s][i]` is rule `i` on sample `s`;
    /// rule numbering is scoped to each sample independently.
    pub fn analyze_batch<S: AsRef<[u8]>>(
        &self,
        samples: &[S],
    ) -> Vec<Vec<Result<MatchResult, RuleError>>> {
        samples
            .iter()
            .map(|s| self.analyze_sample(s.as_ref()))
            .collect()
    }
}
