//! Per-byte exact reference matcher.
//!
//! This is the ground-truth definition of the matching semantics. It
//! simulates, byte by byte, the set of pattern positions that can exactly
//! match the sample prefix consumed so far. The optimized engine in
//! [`crate::rule`] must agree with this reference on every sample.

use crate::rule::MatchResult;
use crate::token::{RuleError, Token, tokenize};

/// Analyze `sample` against `pattern` byte by byte.
///
/// State invariant: after consuming `k` sample bytes, `cur[i]` is true iff
/// the token prefix `tokens[0..i]` matches the consumed sample exactly. A
/// sample prefix is acceptable iff that set is non-empty.
pub fn analyze(pattern: &[u8], sample: &[u8]) -> Result<MatchResult, RuleError> {
    let tokens = tokenize(pattern)?;
    Ok(analyze_tokens(&tokens, sample))
}

/// Reference analysis over pre-tokenized input.
pub fn analyze_tokens(tokens: &[Token], sample: &[u8]) -> MatchResult {
    let m = tokens.len();
    let mut cur = vec![false; m + 1];
    cur[0] = true;
    close_over_stars(&mut cur, tokens);
    let mut longest_prefix = 0usize;
    let mut first_invalid = None;
    for (j, &c) in sample.iter().enumerate() {
        let mut next = vec![false; m + 1];
        for (i, t) in tokens.iter().enumerate() {
            if !cur[i] {
                continue;
            }
            match t {
                Token::Literal(l) => {
                    if *l == c {
                        next[i + 1] = true;
                    }
                }
                Token::Any => next[i + 1] = true,
                Token::Star => {
                    // The star consumes this byte and may also end here.
                    next[i] = true;
                    next[i + 1] = true;
                }
            }
        }
        close_over_stars(&mut next, tokens);
        if !next.iter().any(|&b| b) {
            first_invalid = Some(j);
            return MatchResult {
                matched: false,
                longest_prefix,
                first_invalid,
            };
        }
        cur = next;
        longest_prefix = j + 1;
    }
    MatchResult {
        matched: cur[m],
        longest_prefix,
        first_invalid,
    }
}

/// Epsilon closure: an active star also activates the position after it
/// (matching the empty sequence). Runs to a fixpoint so runs of consecutive
/// stars are handled exactly.
fn close_over_stars(state: &mut [bool], tokens: &[Token]) {
    loop {
        let mut changed = false;
        for i in 0..tokens.len() {
            if state[i] && tokens[i] == Token::Star && !state[i + 1] {
                state[i + 1] = true;
                changed = true;
            }
        }
        if !changed {
            return;
        }
    }
}
