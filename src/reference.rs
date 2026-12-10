use crate::config::{Focus, TailBudget};
use crate::rank::Rank;
use crate::report::{select_direction, QuadrantReport, Report};
use crate::window::{membership_from_groups, TailSide};
use std::collections::HashSet;

/// Independent whole-batch reference.
///
/// It materializes and sorts every coordinate, derives tie-inclusive rank
/// groups directly, and counts all four joint tails by scanning the pairs.
/// It is intentionally separate from the incremental window implementation.
pub fn batch_reference(
    pairs: &[(f64, f64)],
    budget: TailBudget,
    confidence: f64,
    focus: Focus,
) -> Report {
    let n = pairs.len() as u64;
    let target = budget.target(n);

    if n == 0 {
        let quadrants = vec![
            QuadrantReport::build("uu", "upper_upper", 0, 0, None, None, confidence),
            QuadrantReport::build("ll", "lower_lower", 0, 0, None, None, confidence),
            QuadrantReport::build("ul", "upper_lower", 0, 0, None, None, confidence),
            QuadrantReport::build("lu", "lower_upper", 0, 0, None, None, confidence),
        ];
        let (direction, primary) = select_direction(&quadrants, focus);
        return Report {
            status: "empty",
            n: 0,
            records_seen: 0,
            missing_x: 0,
            missing_y: 0,
            invalid_x: 0,
            invalid_y: 0,
            budget,
            target_rank_positions: 0,
            confidence,
            focus,
            direction,
            primary_quadrant: primary,
            distinct_x_rank_levels: 0,
            distinct_y_rank_levels: 0,
            active_rank_levels: 0,
            joint_rank_pairs: 0,
            quadrants,
        };
    }

    let x_values = pairs.iter().map(|(x, _)| *x).collect::<Vec<_>>();
    let y_values = pairs.iter().map(|(_, y)| *y).collect::<Vec<_>>();
    let xu = batch_membership(&x_values, target, TailSide::Upper, n)
        .expect("nonempty upper X reference");
    let xl = batch_membership(&x_values, target, TailSide::Lower, n)
        .expect("nonempty lower X reference");
    let yu = batch_membership(&y_values, target, TailSide::Upper, n)
        .expect("nonempty upper Y reference");
    let yl = batch_membership(&y_values, target, TailSide::Lower, n)
        .expect("nonempty lower Y reference");

    let mut uu = 0_u64;
    let mut ll = 0_u64;
    let mut ul = 0_u64;
    let mut lu = 0_u64;

    for (x, y) in pairs {
        let x = Rank::new(*x);
        let y = Rank::new(*y);
        let x_upper = xu.selected.contains(&x);
        let x_lower = xl.selected.contains(&x);
        let y_upper = yu.selected.contains(&y);
        let y_lower = yl.selected.contains(&y);

        if x_upper && y_upper {
            uu += 1;
        }
        if x_lower && y_lower {
            ll += 1;
        }
        if x_upper && y_lower {
            ul += 1;
        }
        if x_lower && y_upper {
            lu += 1;
        }
    }

    let quadrants = vec![
        QuadrantReport::build("uu", "upper_upper", uu, n, Some(&xu), Some(&yu), confidence),
        QuadrantReport::build("ll", "lower_lower", ll, n, Some(&xl), Some(&yl), confidence),
        QuadrantReport::build("ul", "upper_lower", ul, n, Some(&xu), Some(&yl), confidence),
        QuadrantReport::build("lu", "lower_upper", lu, n, Some(&xl), Some(&yu), confidence),
    ];

    let distinct_x = pairs
        .iter()
        .map(|(x, _)| Rank::new(*x))
        .collect::<HashSet<_>>()
        .len();
    let distinct_y = pairs
        .iter()
        .map(|(_, y)| Rank::new(*y))
        .collect::<HashSet<_>>()
        .len();
    let distinct_pairs = pairs
        .iter()
        .map(|(x, y)| (Rank::new(*x), Rank::new(*y)))
        .collect::<HashSet<_>>()
        .len();

    let (direction, primary) = select_direction(&quadrants, focus);
    Report {
        status: "ok",
        n,
        records_seen: n,
        missing_x: 0,
        missing_y: 0,
        invalid_x: 0,
        invalid_y: 0,
        budget,
        target_rank_positions: target as u64,
        confidence,
        focus,
        direction,
        primary_quadrant: primary,
        distinct_x_rank_levels: distinct_x,
        distinct_y_rank_levels: distinct_y,
        active_rank_levels: distinct_x + distinct_y,
        joint_rank_pairs: distinct_pairs,
        quadrants,
    }
}

fn batch_membership(
    values: &[f64],
    target: usize,
    side: TailSide,
    n: u64,
) -> Option<crate::window::TailMembership> {
    let mut ranks = values
        .iter()
        .map(|value| Rank::new(*value))
        .collect::<Vec<_>>();
    ranks.sort();

    let mut groups = Vec::new();
    for rank in ranks {
        if let Some((last_rank, count)) = groups.last_mut() {
            if *last_rank == rank {
                *count += 1;
                continue;
            }
        }
        groups.push((rank, 1_u64));
    }

    membership_from_groups(groups, target, side, n)
}
