//! Byte-oriented wildcard matching with per-sample diagnostics.
//!
//! Pattern syntax:
//! - `*` matches any byte sequence, including the empty sequence.
//! - `?` matches exactly one arbitrary byte.
//! - `\` escapes the following byte, making it a literal (`\*`, `\?`, `\\`).
//!   A dangling trailing `\` is a per-rule compile error.
//!
//! For every (rule, sample) pair the engine reports the boolean match, the
//! longest acceptable prefix, and the first invalid position. The
//! [`reference`] module defines these quantities with an exact per-byte
//! simulation; [`WildcardRule`] computes them with a fast segment engine and
//! is differentially tested against the reference.
//!
//! Guarantees:
//! - Every compiled rule owns less than 64 KiB of memory.
//! - Rules and samples are fully independent: no matching state is shared
//!   across calls, batches, or rules, and a compile error in one rule never
//!   affects its neighbours.
//! - Empty patterns and all-wildcard patterns are distinct rules with
//!   distinct, well-defined results.

pub mod reference;
pub mod rule;
pub mod ruleset;
pub mod token;

pub use rule::{MatchResult, WildcardRule};
pub use ruleset::RuleSet;
pub use token::{ESCAPE, MAX_PATTERN_TOKENS, RuleError, Token, tokenize};
