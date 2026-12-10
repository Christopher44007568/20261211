use std::cmp::Ordering;
use std::hash::{Hash, Hasher};

/// Order-preserving numeric rank key.
///
/// NaN values are rejected before constructing this type. `-0.0` and `0.0`
/// are the same rank because rank comparisons are based on numeric order.
#[derive(Clone, Copy, Debug)]
pub struct Rank(pub f64);

impl Rank {
    pub fn new(value: f64) -> Self {
        debug_assert!(!value.is_nan(), "NaN cannot receive a rank");
        Rank(if value == 0.0 { 0.0 } else { value })
    }

    pub fn value(self) -> f64 {
        self.0
    }
}

impl PartialEq for Rank {
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0
    }
}

impl Eq for Rank {}

impl Hash for Rank {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.to_bits().hash(state);
    }
}

impl Ord for Rank {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0)
    }
}

impl PartialOrd for Rank {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[cfg(test)]
mod tests {
    use super::Rank;
    use std::collections::HashSet;

    #[test]
    fn zero_signs_share_rank() {
        assert_eq!(Rank::new(-0.0), Rank::new(0.0));
        let mut set = HashSet::new();
        set.insert(Rank::new(-0.0));
        set.insert(Rank::new(0.0));
        assert_eq!(set.len(), 1);
    }
}
