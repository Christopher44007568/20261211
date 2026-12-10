use crate::rank::Rank;
use std::collections::HashMap;

/// Sparse joint rank-group counts with both coordinate indexes.
///
/// The indexes let a deactivated marginal rank remove all associated joint
/// cells without scanning the whole table.
pub struct JointIndex {
    forward: HashMap<Rank, HashMap<Rank, u64>>,
    reverse: HashMap<Rank, HashMap<Rank, u64>>,
}

impl JointIndex {
    pub fn new() -> Self {
        JointIndex {
            forward: HashMap::new(),
            reverse: HashMap::new(),
        }
    }

    pub fn add(&mut self, x: Rank, y: Rank) {
        *self.forward.entry(x).or_default().entry(y).or_insert(0) += 1;
        *self.reverse.entry(y).or_default().entry(x).or_insert(0) += 1;
    }

    pub fn remove_x(&mut self, x: Rank) {
        if let Some(y_map) = self.forward.remove(&x) {
            for y in y_map.keys() {
                if let Some(x_map) = self.reverse.get_mut(y) {
                    x_map.remove(&x);
                    if x_map.is_empty() {
                        self.reverse.remove(y);
                    }
                }
            }
        }
    }

    pub fn remove_y(&mut self, y: Rank) {
        if let Some(x_map) = self.reverse.remove(&y) {
            for x in x_map.keys() {
                if let Some(y_map) = self.forward.get_mut(x) {
                    y_map.remove(&y);
                    if y_map.is_empty() {
                        self.forward.remove(x);
                    }
                }
            }
        }
    }

    pub fn forward(&self) -> &HashMap<Rank, HashMap<Rank, u64>> {
        &self.forward
    }

    pub fn pair_count(&self) -> usize {
        self.forward.values().map(HashMap::len).sum()
    }
}

impl Default for JointIndex {
    fn default() -> Self {
        Self::new()
    }
}
