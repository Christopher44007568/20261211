use crate::config::{Focus, TailBudget};
use crate::interval::clopper_pearson;
use crate::window::TailMembership;

#[derive(Clone, Debug)]
pub struct EndpointReport {
    pub tail: &'static str,
    pub cutoff_value: Option<f64>,
    pub observed_extreme_value: Option<f64>,
    pub average_rank_cutoff: Option<f64>,
    pub tail_count: u64,
    pub cutoff_tie_count: u64,
}

impl EndpointReport {
    fn from_membership(membership: Option<&TailMembership>) -> Self {
        match membership {
            Some(m) => EndpointReport {
                tail: m.side.as_str(),
                cutoff_value: Some(m.cutoff.value()),
                observed_extreme_value: Some(m.extreme.value()),
                average_rank_cutoff: Some(m.average_rank_cutoff),
                tail_count: m.count,
                cutoff_tie_count: m.cutoff_tie_count,
            },
            None => EndpointReport {
                tail: "unknown",
                cutoff_value: None,
                observed_extreme_value: None,
                average_rank_cutoff: None,
                tail_count: 0,
                cutoff_tie_count: 0,
            },
        }
    }

    fn to_json(&self, indent: &str) -> String {
        format!(
            "{indent}{{\n\
{indent}  \"tail\": \"{}\",\n\
{indent}  \"cutoff_value\": {},\n\
{indent}  \"observed_extreme_value\": {},\n\
{indent}  \"average_rank_cutoff\": {},\n\
{indent}  \"tail_count\": {},\n\
{indent}  \"cutoff_tie_count\": {}\n\
{indent}}}",
            self.tail,
            json_number(self.cutoff_value),
            json_number(self.observed_extreme_value),
            json_number(self.average_rank_cutoff),
            self.tail_count,
            self.cutoff_tie_count,
        )
    }
}

#[derive(Clone, Debug)]
pub struct QuadrantReport {
    pub key: &'static str,
    pub orientation: &'static str,
    pub joint_count: u64,
    pub sample_n: u64,
    pub joint_tail_probability: Option<f64>,
    pub marginal_x_count: u64,
    pub marginal_y_count: u64,
    pub conditional_y_given_x: Option<f64>,
    pub conditional_x_given_y: Option<f64>,
    pub independence_expected: Option<f64>,
    pub dependence_ratio: Option<f64>,
    pub association: &'static str,
    pub confidence: f64,
    pub interval_low: Option<f64>,
    pub interval_high: Option<f64>,
    pub x_endpoint: EndpointReport,
    pub y_endpoint: EndpointReport,
}

impl QuadrantReport {
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        key: &'static str,
        orientation: &'static str,
        joint_count: u64,
        n: u64,
        x_membership: Option<&TailMembership>,
        y_membership: Option<&TailMembership>,
        confidence: f64,
    ) -> Self {
        let mx = x_membership.map_or(0, |m| m.count);
        let my = y_membership.map_or(0, |m| m.count);

        let (probability, cyx, cxy, expected, ratio, interval) = if n == 0 {
            (None, None, None, None, None, None)
        } else {
            let probability = joint_count as f64 / n as f64;
            let cyx = if mx > 0 {
                Some(joint_count as f64 / mx as f64)
            } else {
                None
            };
            let cxy = if my > 0 {
                Some(joint_count as f64 / my as f64)
            } else {
                None
            };
            let expected = mx as f64 * my as f64 / n as f64;
            let ratio = if expected > 0.0 {
                Some(probability / expected)
            } else {
                None
            };
            let (low, high) = clopper_pearson(joint_count, n, confidence);
            (
                Some(probability),
                cyx,
                cxy,
                Some(expected),
                ratio,
                Some((low, high)),
            )
        };

        let association = if n == 0 || joint_count == 0 {
            if n == 0 {
                "empty"
            } else {
                "absent"
            }
        } else {
            let observed = joint_count as u128 * n as u128;
            let independent = mx as u128 * my as u128;
            match observed.cmp(&independent) {
                std::cmp::Ordering::Greater => "positive_excess",
                std::cmp::Ordering::Less => "negative_deficit",
                std::cmp::Ordering::Equal => "independent",
            }
        };

        QuadrantReport {
            key,
            orientation,
            joint_count,
            sample_n: n,
            joint_tail_probability: probability,
            marginal_x_count: mx,
            marginal_y_count: my,
            conditional_y_given_x: cyx,
            conditional_x_given_y: cxy,
            independence_expected: expected,
            dependence_ratio: ratio,
            association,
            confidence,
            interval_low: interval.map(|(low, _)| low),
            interval_high: interval.map(|(_, high)| high),
            x_endpoint: EndpointReport::from_membership(x_membership),
            y_endpoint: EndpointReport::from_membership(y_membership),
        }
    }

    pub fn to_json(&self) -> String {
        let interval = match (self.interval_low, self.interval_high) {
            (Some(low), Some(high)) => format!(
                "{{\n\
        \"method\": \"clopper_pearson\",\n\
        \"confidence\": {},\n\
        \"lower\": {},\n\
        \"upper\": {}\n\
      }}",
                json_number(Some(self.confidence)),
                json_number(Some(low)),
                json_number(Some(high)),
            ),
            _ => "null".to_string(),
        };

        format!(
            r#"    {{
      "key": "{}",
      "orientation": "{}",
      "joint_count": {},
      "sample_n": {},
      "joint_tail_probability": {},
      "marginal_x_tail_count": {},
      "marginal_y_tail_count": {},
      "conditional_y_given_x": {},
      "conditional_x_given_y": {},
      "independence_expected_count": {},
      "dependence_ratio": {},
      "association": "{}",
      "probability_interval": {},
      "x_tail_endpoint": {},
      "y_tail_endpoint": {}
    }}"#,
            self.key,
            self.orientation,
            self.joint_count,
            self.sample_n,
            json_number(self.joint_tail_probability),
            self.marginal_x_count,
            self.marginal_y_count,
            json_number(self.conditional_y_given_x),
            json_number(self.conditional_x_given_y),
            json_number(self.independence_expected),
            json_number(self.dependence_ratio),
            self.association,
            interval,
            self.x_endpoint.to_json("      "),
            self.y_endpoint.to_json("      "),
        )
    }
}

#[derive(Clone, Debug)]
pub struct Report {
    pub status: &'static str,
    pub n: u64,
    pub records_seen: u64,
    pub missing_x: u64,
    pub missing_y: u64,
    pub invalid_x: u64,
    pub invalid_y: u64,
    pub budget: TailBudget,
    pub target_rank_positions: u64,
    pub confidence: f64,
    pub focus: Focus,
    pub direction: String,
    pub primary_quadrant: String,
    pub distinct_x_rank_levels: usize,
    pub distinct_y_rank_levels: usize,
    pub active_rank_levels: usize,
    pub joint_rank_pairs: usize,
    pub quadrants: Vec<QuadrantReport>,
}

impl Report {
    pub fn to_json(&self) -> String {
        let quadrants = self
            .quadrants
            .iter()
            .map(QuadrantReport::to_json)
            .collect::<Vec<_>>()
            .join(",\n");

        format!(
            r#"{{
  "status": "{}",
  "n": {},
  "sample": {{
    "complete_pairs": {},
    "records_seen": {},
    "missing_x": {},
    "missing_y": {},
    "invalid_x": {},
    "invalid_y": {}
  }},
  "budget": {{
    "kind": "{}",
    "value": {},
    "target_rank_positions": {},
    "confidence": {}
  }},
  "direction": {},
  "primary_quadrant": {},
  "state": {{
    "distinct_x_rank_levels": {},
    "distinct_y_rank_levels": {},
    "active_rank_levels": {},
    "joint_rank_pairs": {}
  }},
  "quadrants": [
{}
  ]
}}"#,
            self.status,
            self.n,
            self.n,
            self.records_seen,
            self.missing_x,
            self.missing_y,
            self.invalid_x,
            self.invalid_y,
            self.budget.kind(),
            json_number(Some(self.budget.value())),
            self.target_rank_positions,
            json_number(Some(self.confidence)),
            json_string(&self.direction),
            json_string(&self.primary_quadrant),
            self.distinct_x_rank_levels,
            self.distinct_y_rank_levels,
            self.active_rank_levels,
            self.joint_rank_pairs,
            quadrants,
        )
    }
}

pub fn json_number(value: Option<f64>) -> String {
    match value {
        Some(v) if v.is_finite() => format!("{v}"),
        _ => "null".to_string(),
    }
}

pub fn json_string(value: &str) -> String {
    let mut escaped = String::with_capacity(value.len() + 2);
    escaped.push('"');
    for ch in value.chars() {
        match ch {
            '"' => escaped.push_str("\\\""),
            '\\' => escaped.push_str("\\\\"),
            '\n' => escaped.push_str("\\n"),
            '\r' => escaped.push_str("\\r"),
            '\t' => escaped.push_str("\\t"),
            ch if (ch as u32) < 0x20 => {
                escaped.push_str(&format!("\\u{:04x}", ch as u32));
            }
            ch => escaped.push(ch),
        }
    }
    escaped.push('"');
    escaped
}

/// Choose the reported tail direction.
///
/// `Auto` uses the largest observed-to-independent ratio among the four exact
/// joint quadrants. It never substitutes a global correlation.
pub fn select_direction(quadrants: &[QuadrantReport], focus: Focus) -> (String, String) {
    let by_key = |key: &str| quadrants.iter().find(|q| q.key == key);

    match focus {
        Focus::Upper => ("upper".to_string(), "uu".to_string()),
        Focus::Lower => ("lower".to_string(), "ll".to_string()),
        Focus::Cross => {
            let chosen = ["ul", "lu"]
                .into_iter()
                .filter_map(by_key)
                .max_by(|a, b| {
                    a.dependence_ratio
                        .unwrap_or(0.0)
                        .partial_cmp(&b.dependence_ratio.unwrap_or(0.0))
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .unwrap_or_else(|| quadrants.first().expect("four quadrants"));
            ("cross".to_string(), chosen.key.to_string())
        }
        Focus::Auto => {
            if quadrants.iter().all(|q| q.joint_count == 0) {
                return ("none".to_string(), "none".to_string());
            }
            let chosen = quadrants
                .iter()
                .max_by(|a, b| {
                    a.dependence_ratio
                        .unwrap_or(0.0)
                        .partial_cmp(&b.dependence_ratio.unwrap_or(0.0))
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .expect("four quadrants");
            let direction = match chosen.key {
                "uu" => "upper",
                "ll" => "lower",
                _ => "cross",
            };
            (direction.to_string(), chosen.key.to_string())
        }
    }
}
