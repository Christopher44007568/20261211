//! Batch modular-exponentiation calculator.
//!
//! Computes `base^exponent mod modulus` over batches of arbitrary-precision
//! requests. Highlights:
//!
//! * exact big-integer arithmetic with no probabilistic step or truncation;
//! * three explicit, whole-request failure causes (overflow, zero modulus,
//!   non-invertible base) — a failed request never yields a partial value;
//! * bounded memoisation keyed on the normalised request, so state cannot
//!   leak across different moduli;
//! * constant-size reusable scratch storage and right-to-left binary
//!   exponentiation, giving a large, deterministic speedup over naive
//!   per-request repeated multiplication.

mod cache;
mod core;
mod engine;
mod error;
mod limit;
mod model;

pub use engine::{BatchEngine, ResourceAccount, naive_mul_count, naive_pow};
pub use error::ModpowError;
pub use limit::Limits;
pub use model::{BatchReport, Entry, Request};

use num_bigint::BigInt;

/// Error returned when a textual request cannot be decoded. Kept separate from
/// [`ModpowError`] so the three arithmetic failure causes stay exactly three.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParseError {
    pub line: usize,
    pub reason: String,
}

impl std::fmt::Display for ParseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "line {}: {}", self.line, self.reason)
    }
}

impl std::error::Error for ParseError {}

/// Parse one whitespace-separated line: `base exponent modulus`.
///
/// Each token must be a valid signed decimal integer (an optional `+`/`-`
/// followed by digits). `line` is the 1-based line number, echoed in errors.
///
/// # Errors
/// Returns [`ParseError`] if the line does not contain exactly three integers.
pub fn parse_request(line: &str, line_no: usize) -> Result<Request, ParseError> {
    let tokens: Vec<&str> = line.split_whitespace().collect();
    if tokens.len() != 3 {
        return Err(ParseError {
            line: line_no,
            reason: format!(
                "expected exactly 3 integers (base exponent modulus), found {}",
                tokens.len()
            ),
        });
    }

    let mut values = Vec::with_capacity(3);
    for token in &tokens {
        let value = token.parse::<BigInt>().map_err(|e| ParseError {
            line: line_no,
            reason: format!("invalid integer '{token}': {e}"),
        })?;
        values.push(value);
    }

    Ok(Request::new(
        values[0].clone(),
        values[1].clone(),
        values[2].clone(),
    ))
}

/// Parse many lines, skipping blanks. The first malformed line fails fast.
///
/// # Errors
/// Returns [`ParseError`] for the first line that cannot be decoded.
pub fn parse_input(input: &str) -> Result<Vec<Request>, ParseError> {
    let mut requests = Vec::new();
    for (idx, raw) in input.lines().enumerate() {
        if raw.trim().is_empty() {
            continue;
        }
        requests.push(parse_request(raw, idx + 1)?);
    }
    Ok(requests)
}
