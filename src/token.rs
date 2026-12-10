//! Pattern tokenization: escapes, wildcards, and pattern-level errors.

/// A single pattern token after escape processing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Token {
    /// A literal byte that must match exactly.
    Literal(u8),
    /// `?` — matches exactly one arbitrary byte.
    Any,
    /// `*` — matches any sequence of bytes, including the empty sequence.
    Star,
}

/// Errors that make a single rule unusable. Errors are per-rule: one bad
/// pattern never affects the compilation or matching state of any other rule.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RuleError {
    /// The pattern ends with a lone escape character `\`.
    TrailingEscape {
        /// Byte offset of the dangling `\` inside the pattern.
        pos: usize,
    },
    /// The pattern has more tokens than [`MAX_PATTERN_TOKENS`].
    PatternTooLong {
        /// Number of tokens the pattern expands to.
        len: usize,
        /// Maximum supported token count.
        max: usize,
    },
    /// A rule index outside `0..rule_count` was requested.
    RuleIndexOutOfBounds {
        /// The offending index.
        index: usize,
    },
}

impl std::fmt::Display for RuleError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RuleError::TrailingEscape { pos } => {
                write!(f, "pattern ends with a dangling escape at byte {pos}")
            }
            RuleError::PatternTooLong { len, max } => {
                write!(f, "pattern expands to {len} tokens, maximum is {max}")
            }
            RuleError::RuleIndexOutOfBounds { index } => {
                write!(f, "rule index {index} is out of bounds")
            }
        }
    }
}

impl std::error::Error for RuleError {}

/// Maximum number of tokens a single pattern may expand to. Chosen so that
/// every compiled rule stays well below the 64 KiB per-rule memory budget.
pub const MAX_PATTERN_TOKENS: usize = 30_000;

/// Escape byte. The byte following `\` is always treated as a literal,
/// so `\*` matches a literal asterisk and `\\` matches a literal backslash.
pub const ESCAPE: u8 = b'\\';

/// Tokenize a pattern, resolving escapes.
///
/// Consecutive `*` tokens are collapsed into one. This never changes the
/// accepted language, the longest acceptable prefix, or the first invalid
/// position of any sample, because all three are defined purely in terms of
/// the pattern's language.
pub fn tokenize(pattern: &[u8]) -> Result<Vec<Token>, RuleError> {
    let mut tokens = Vec::with_capacity(pattern.len());
    let mut i = 0;
    while i < pattern.len() {
        match pattern[i] {
            ESCAPE => {
                if i + 1 >= pattern.len() {
                    return Err(RuleError::TrailingEscape { pos: i });
                }
                tokens.push(Token::Literal(pattern[i + 1]));
                i += 2;
            }
            b'*' => {
                if tokens.last() != Some(&Token::Star) {
                    tokens.push(Token::Star);
                }
                i += 1;
            }
            b'?' => {
                tokens.push(Token::Any);
                i += 1;
            }
            c => {
                tokens.push(Token::Literal(c));
                i += 1;
            }
        }
    }
    if tokens.len() > MAX_PATTERN_TOKENS {
        return Err(RuleError::PatternTooLong {
            len: tokens.len(),
            max: MAX_PATTERN_TOKENS,
        });
    }
    Ok(tokens)
}
