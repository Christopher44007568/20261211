//! Compiled wildcard rule and the matching engine.
//!
//! Matching model (per sample):
//! - `matched`: the whole sample is in the pattern's language.
//! - `longest_prefix`: the longest leading slice of the sample that is a
//!   prefix of some string in the pattern's language.
//! - `first_invalid`: index of the first sample byte after which no string
//!   in the language starts with the consumed prefix; `None` when the whole
//!   sample is still an acceptable prefix.
//!
//! Engine structure: a pattern is `prefix_segment STAR remainder`. The
//! anchored prefix segment is compared token-wise (word-at-a-time). Once the
//! remainder starts with `*`, every further prefix of the sample stays
//! acceptable (the star absorbs anything), so only the boolean result needs
//! a segment-order scan over the remainder.

use crate::token::{RuleError, Token, tokenize};

/// Result of matching one compiled rule against one sample.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MatchResult {
    /// Whether the entire sample matches the pattern.
    pub matched: bool,
    /// Length of the longest leading slice of the sample that could still be
    /// extended (by appending more bytes) into a full match.
    pub longest_prefix: usize,
    /// Index of the first sample byte that makes the sample unacceptable as a
    /// prefix of any matching string. `None` when the whole sample is an
    /// acceptable prefix. Always equals `longest_prefix` when `Some`.
    pub first_invalid: Option<usize>,
}

/// A run of non-star tokens, stored as parallel byte arrays so eight token
/// positions can be checked with three word operations.
#[derive(Debug, Clone)]
struct Segment {
    /// Literal byte per position (0 where the token is `?`).
    lit: Vec<u8>,
    /// 0xFF where the token is a literal, 0x00 where it is `?`.
    msk: Vec<u8>,
    /// Index of a literal position used as the search anchor, or `NONE`.
    anchor: usize,
}

const NONE: usize = usize::MAX;

impl Segment {
    fn from_tokens(tokens: &[Token]) -> Segment {
        let mut lit = Vec::with_capacity(tokens.len());
        let mut msk = Vec::with_capacity(tokens.len());
        let mut anchor = NONE;
        for (i, t) in tokens.iter().enumerate() {
            match t {
                Token::Literal(b) => {
                    lit.push(*b);
                    msk.push(0xFF);
                    if anchor == NONE {
                        anchor = i;
                    }
                }
                Token::Any => {
                    lit.push(0);
                    msk.push(0x00);
                }
                Token::Star => unreachable!("segments never contain stars"),
            }
        }
        Segment { lit, msk, anchor }
    }

    #[inline]
    fn len(&self) -> usize {
        self.lit.len()
    }
}

/// Token-wise equality of `s` against the segment at offset 0.
/// Caller guarantees `s.len() == seg.len()`.
#[inline]
fn segment_matches(seg: &Segment, s: &[u8]) -> bool {
    debug_assert_eq!(s.len(), seg.lit.len());
    let mut i = 0;
    while i + 8 <= s.len() {
        let a = u64::from_le_bytes(s[i..i + 8].try_into().unwrap());
        let b = u64::from_le_bytes(seg.lit[i..i + 8].try_into().unwrap());
        let k = u64::from_le_bytes(seg.msk[i..i + 8].try_into().unwrap());
        if (a ^ b) & k != 0 {
            return false;
        }
        i += 8;
    }
    while i < s.len() {
        if (s[i] ^ seg.lit[i]) & seg.msk[i] != 0 {
            return false;
        }
        i += 1;
    }
    true
}

/// Length of the longest token-wise match between the segment and the start
/// of `s`, capped at `min(seg.len(), s.len())`.
#[inline]
fn prefix_match_len(seg: &Segment, s: &[u8]) -> usize {
    let lim = seg.lit.len().min(s.len());
    let mut i = 0;
    while i + 8 <= lim {
        let a = u64::from_le_bytes(s[i..i + 8].try_into().unwrap());
        let b = u64::from_le_bytes(seg.lit[i..i + 8].try_into().unwrap());
        let k = u64::from_le_bytes(seg.msk[i..i + 8].try_into().unwrap());
        let diff = (a ^ b) & k;
        if diff != 0 {
            return i + (diff.trailing_zeros() as usize) / 8;
        }
        i += 8;
    }
    while i < lim {
        if (s[i] ^ seg.lit[i]) & seg.msk[i] != 0 {
            return i;
        }
        i += 1;
    }
    lim
}

const LO: u64 = 0x0101_0101_0101_0101;
const HI: u64 = 0x8080_8080_8080_8080;

/// Word-at-a-time `memchr`.
#[inline]
fn memchr(needle: u8, hay: &[u8]) -> Option<usize> {
    let broadcast = LO * needle as u64;
    let mut i = 0;
    while i + 8 <= hay.len() {
        let w = u64::from_le_bytes(hay[i..i + 8].try_into().unwrap()) ^ broadcast;
        let zero = w.wrapping_sub(LO) & !w & HI;
        if zero != 0 {
            return Some(i + (zero.trailing_zeros() as usize) / 8);
        }
        i += 8;
    }
    while i < hay.len() {
        if hay[i] == needle {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// Leftmost position `>= from` where `seg` matches `sample`, if any.
#[inline]
fn find_leftmost(seg: &Segment, sample: &[u8], from: usize) -> Option<usize> {
    let slen = seg.len();
    let n = sample.len();
    if slen > n || from > n - slen {
        return None;
    }
    if seg.anchor == NONE {
        // All tokens are `?`: matches wherever it fits.
        return Some(from);
    }
    let anchor_byte = seg.lit[seg.anchor];
    // Exclusive upper bound for the anchor byte position.
    let anchor_end = n - (slen - seg.anchor - 1);
    let mut apos = from + seg.anchor;
    while apos < anchor_end {
        let idx = apos + memchr(anchor_byte, &sample[apos..anchor_end])?;
        let q = idx - seg.anchor;
        if segment_matches(seg, &sample[q..q + slen]) {
            return Some(q);
        }
        apos = idx + 1;
    }
    None
}

/// A compiled wildcard rule. Compilation is pure: a rule holds no matching
/// state, so concurrent, repeated, or interleaved analyses never interfere.
#[derive(Debug, Clone)]
pub struct WildcardRule {
    /// Anchored leading segment (tokens before the first `*`). Empty when the
    /// pattern starts with `*` or is all stars.
    prefix: Segment,
    /// Segments between stars, in order. Empty when the pattern has no star.
    segments: Vec<Segment>,
    /// Whether the pattern contains at least one `*`.
    has_star: bool,
    /// Whether the pattern ends with `*`.
    trailing_star: bool,
    /// Number of tokens after escape processing and star collapsing.
    token_count: usize,
}

impl WildcardRule {
    /// Compile a pattern. Returns a per-rule error for invalid patterns
    /// (dangling escape, excessive length) without touching any other rule.
    pub fn compile(pattern: &[u8]) -> Result<Self, RuleError> {
        let tokens = tokenize(pattern)?;
        Ok(Self::from_tokens(&tokens))
    }

    /// Build a rule from already-tokenized input.
    pub fn from_tokens(tokens: &[Token]) -> Self {
        let has_star = tokens.contains(&Token::Star);
        let trailing_star = tokens.last() == Some(&Token::Star);

        // Split tokens at stars: [prefix, seg1, seg2, ...]. Because
        // consecutive stars were collapsed at tokenize time, every segment
        // after the first is non-empty unless the pattern is a single star.
        let mut parts: Vec<&[Token]> = Vec::new();
        let mut start = 0;
        for (i, t) in tokens.iter().enumerate() {
            if *t == Token::Star {
                parts.push(&tokens[start..i]);
                start = i + 1;
            }
        }
        parts.push(&tokens[start..]);

        let prefix = Segment::from_tokens(parts[0]);
        let segments: Vec<Segment> = parts[1..]
            .iter()
            .filter(|p| !p.is_empty())
            .map(|p| Segment::from_tokens(p))
            .collect();

        WildcardRule {
            prefix,
            segments,
            has_star,
            trailing_star,
            token_count: tokens.len(),
        }
    }

    /// Bytes of heap memory owned by this rule. Guaranteed `< 64 KiB` for
    /// every successfully compiled rule.
    pub fn memory_bytes(&self) -> usize {
        let seg_bytes = |s: &Segment| s.lit.len() + s.msk.len();
        let body: usize = self.segments.iter().map(seg_bytes).sum();
        std::mem::size_of::<Self>()
            + seg_bytes(&self.prefix)
            + body
            + self.segments.len() * std::mem::size_of::<Segment>()
    }

    /// Number of tokens the pattern expanded to.
    pub fn token_count(&self) -> usize {
        self.token_count
    }

    /// Analyze one sample. State is fully local to this call.
    pub fn analyze(&self, sample: &[u8]) -> MatchResult {
        let n = sample.len();
        let k0 = prefix_match_len(&self.prefix, sample);
        if k0 < self.prefix.len() {
            // The sample diverged from the anchored prefix segment (or ran
            // out of bytes before completing it).
            return MatchResult {
                matched: false,
                longest_prefix: k0,
                first_invalid: if k0 < n { Some(k0) } else { None },
            };
        }
        if !self.has_star {
            // Pure literal/`?` pattern: acceptable prefixes are exactly the
            // token-wise matching prefixes, and a full match needs equal
            // lengths.
            return MatchResult {
                matched: n == self.prefix.len(),
                longest_prefix: k0,
                first_invalid: if k0 < n { Some(k0) } else { None },
            };
        }
        // The remainder of the pattern starts with `*`, which absorbs any
        // continuation, so the whole sample stays an acceptable prefix.
        MatchResult {
            matched: self.match_remainder(&sample[k0..]),
            longest_prefix: n,
            first_invalid: None,
        }
    }

    /// Boolean full-match check. Equivalent to `analyze(sample).matched`.
    pub fn is_match(&self, sample: &[u8]) -> bool {
        self.analyze(sample).matched
    }

    /// Match the pattern remainder (which starts with `*`) against `sample`.
    fn match_remainder(&self, sample: &[u8]) -> bool {
        let n = sample.len();
        let mut pos = 0usize;
        for (i, seg) in self.segments.iter().enumerate() {
            let last = i + 1 == self.segments.len();
            if last && !self.trailing_star {
                // The final segment must end exactly at the end of sample.
                if seg.len() > n {
                    return false;
                }
                let q = n - seg.len();
                if q < pos {
                    return false;
                }
                return segment_matches(seg, &sample[q..]);
            }
            match find_leftmost(seg, sample, pos) {
                Some(q) => pos = q + seg.len(),
                None => return false,
            }
        }
        true
    }
}
