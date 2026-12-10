use crate::rank::Rank;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TailSide {
    Upper,
    Lower,
}

impl TailSide {
    pub fn as_str(self) -> &'static str {
        match self {
            TailSide::Upper => "upper",
            TailSide::Lower => "lower",
        }
    }
}

/// The complete tie-inclusive rank group set for one tail.
#[derive(Clone, Debug)]
pub struct TailMembership {
    pub side: TailSide,
    /// Boundary value. Equal values are all included.
    pub cutoff: Rank,
    /// Most extreme observed value in the selected tail.
    pub extreme: Rank,
    pub count: u64,
    pub more_extreme_count: u64,
    pub cutoff_tie_count: u64,
    /// Average rank of the boundary tie group in the full coordinate sample.
    pub average_rank_cutoff: f64,
    pub selected: HashSet<Rank>,
    /// Selected groups ordered from most extreme toward the cutoff.
    pub groups: Vec<(Rank, u64)>,
}

/// Incremental tie-aware tail window.
///
/// For an upper window the smallest retained group is at the heap root and is
/// removed when enough more extreme observations remain. For a lower window
/// the largest retained group is removed by the symmetric rule.
pub struct TailWindow {
    side: TailSide,
    counts: HashMap<Rank, u64>,
    upper_heap: BinaryHeap<Reverse<Rank>>,
    lower_heap: BinaryHeap<Rank>,
    retained_count: u64,
}

impl TailWindow {
    pub fn upper() -> Self {
        TailWindow {
            side: TailSide::Upper,
            counts: HashMap::new(),
            upper_heap: BinaryHeap::new(),
            lower_heap: BinaryHeap::new(),
            retained_count: 0,
        }
    }

    pub fn lower() -> Self {
        TailWindow {
            side: TailSide::Lower,
            counts: HashMap::new(),
            upper_heap: BinaryHeap::new(),
            lower_heap: BinaryHeap::new(),
            retained_count: 0,
        }
    }

    pub fn contains(&self, value: &Rank) -> bool {
        self.counts.contains_key(value)
    }

    pub fn group_count(&self) -> usize {
        self.counts.len()
    }

    pub fn rank_keys(&self) -> impl Iterator<Item = Rank> + '_ {
        self.counts.keys().copied()
    }

    /// Add one observation and trim to `retention` rank positions.
    /// Returns rank groups removed by this update.
    pub fn add(&mut self, value: Rank, retention: usize) -> Vec<Rank> {
        let existed = self.counts.contains_key(&value);
        *self.counts.entry(value).or_insert(0) += 1;
        self.retained_count += 1;

        if !existed {
            match self.side {
                TailSide::Upper => self.upper_heap.push(Reverse(value)),
                TailSide::Lower => self.lower_heap.push(value),
            }
        }

        let mut removed = Vec::new();
        loop {
            let root = match self.side {
                TailSide::Upper => self.upper_heap.peek().map(|Reverse(rank)| *rank),
                TailSide::Lower => self.lower_heap.peek().copied(),
            };
            let Some(root) = root else { break };
            let root_count = *self.counts.get(&root).unwrap_or(&0);

            // Removing the root is safe only when the remaining complete tie
            // groups still cover the requested number of rank positions.
            if self.retained_count.saturating_sub(root_count) >= retention as u64 {
                match self.side {
                    TailSide::Upper => {
                        self.upper_heap.pop();
                    }
                    TailSide::Lower => {
                        self.lower_heap.pop();
                    }
                }
                self.counts.remove(&root);
                self.retained_count -= root_count;
                removed.push(root);
            } else {
                break;
            }
        }

        removed
    }

    /// Derive the final tie-inclusive membership for `target` positions.
    pub fn membership(&self, target: usize, total_n: u64) -> Option<TailMembership> {
        let groups = self
            .counts
            .iter()
            .map(|(rank, count)| (*rank, *count))
            .collect::<Vec<_>>();
        membership_from_groups(groups, target, self.side, total_n)
    }
}

/// Build membership from rank groups ordered by this tail's extreme direction.
pub fn membership_from_groups(
    mut groups: Vec<(Rank, u64)>,
    target: usize,
    side: TailSide,
    total_n: u64,
) -> Option<TailMembership> {
    if groups.is_empty() || total_n == 0 {
        return None;
    }

    groups.sort_by(|(left, _), (right, _)| match side {
        TailSide::Upper => right.cmp(left),
        TailSide::Lower => left.cmp(right),
    });

    let mut cumulative = 0_u64;
    let mut cutoff_index = groups.len() - 1;
    for (index, (_, count)) in groups.iter().enumerate() {
        cumulative += *count;
        if cumulative >= target as u64 {
            cutoff_index = index;
            break;
        }
    }

    let selected_groups = groups[..=cutoff_index].to_vec();
    let cutoff = selected_groups
        .last()
        .map(|(rank, _)| *rank)
        .expect("selected group exists");
    let cutoff_tie_count = selected_groups
        .last()
        .map(|(_, count)| *count)
        .expect("cutoff group exists");
    let more_extreme_count: u64 = selected_groups[..cutoff_index]
        .iter()
        .map(|(_, count)| *count)
        .sum();
    let count: u64 = selected_groups.iter().map(|(_, count)| *count).sum();
    let extreme = selected_groups
        .first()
        .map(|(rank, _)| *rank)
        .expect("extreme group exists");

    // For an upper cutoff group, more_extreme_count is the number of values
    // above the tie. For a lower cutoff, it is the number below the tie.
    let average_rank_cutoff = match side {
        TailSide::Upper => {
            total_n as f64 - more_extreme_count as f64 - (cutoff_tie_count as f64 - 1.0) / 2.0
        }
        TailSide::Lower => more_extreme_count as f64 + (cutoff_tie_count as f64 + 1.0) / 2.0,
    };

    let selected = selected_groups.iter().map(|(rank, _)| *rank).collect();
    Some(TailMembership {
        side,
        cutoff,
        extreme,
        count,
        more_extreme_count,
        cutoff_tie_count,
        average_rank_cutoff,
        selected,
        groups: selected_groups,
    })
}
