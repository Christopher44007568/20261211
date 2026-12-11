//! A strict, chunk-incremental TOML parser.
//!
//! The parser is intentionally push based.  Call [`StreamParser::push`] with
//! arbitrary byte slices and inspect the returned events; call
//! [`StreamParser::finish`] once at end of input.  Offsets in events and
//! errors are absolute byte offsets in the complete input, so results do not
//! depend on how the input was split into chunks.

mod error;
mod frame;
mod parser;
mod schema;
mod value;

pub use error::{ErrorKind, ParseError};
pub use value::{DateTimeKind, Value};

use std::fmt;
use std::sync::Arc;

use smallvec::SmallVec;

/// One component of a key path.
#[derive(Clone, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
pub enum PathSegment {
    Key(Arc<str>),
    Index(usize),
}

/// A complete key path.  Array-table elements are represented by
/// [`PathSegment::Index`].
#[derive(Clone, Debug, Default, Eq, PartialEq, Hash, Ord, PartialOrd)]
pub struct Path(pub SmallVec<[PathSegment; 3]>);

impl Path {
    pub fn as_slice(&self) -> &[PathSegment] {
        &self.0
    }
}

impl From<Vec<PathSegment>> for Path {
    fn from(segments: Vec<PathSegment>) -> Self {
        Self(segments.into())
    }
}

impl fmt::Display for Path {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (index, segment) in self.0.iter().enumerate() {
            match segment {
                PathSegment::Key(key) => {
                    if index != 0 {
                        f.write_str(".")?;
                    }
                    write_key(f, key)?;
                }
                PathSegment::Index(value) => write!(f, "[{value}]")?,
            }
        }
        Ok(())
    }
}

fn write_key(f: &mut fmt::Formatter<'_>, key: &str) -> fmt::Result {
    if key
        .bytes()
        .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'-')
        && !key.is_empty()
    {
        f.write_str(key)
    } else {
        write!(f, "{key:?}")
    }
}

/// One parsed key/value assignment.
#[derive(Clone, Debug, PartialEq)]
pub struct Event {
    /// Absolute byte offset at the beginning of the value token.
    pub start: u64,
    /// Absolute byte offset immediately after the value token.
    pub end: u64,
    pub path: Path,
    pub value: Value,
}

/// Maximum bytes retained for an unfinished statement.  Keeping this below
/// 64 KiB makes the framing state independently bounded.  Values larger than
/// this are rejected with [`ErrorKind::LimitExceeded`].
pub const MAX_PENDING_BYTES: usize = 48 * 1024;

/// Push-based parser for one TOML document at a time.
pub struct StreamParser {
    frame: frame::Framer,
    schema: schema::Schema,
    failed: Option<ParseError>,
}

impl Default for StreamParser {
    fn default() -> Self {
        Self::new()
    }
}

impl StreamParser {
    pub fn new() -> Self {
        Self {
            frame: frame::Framer::new(),
            schema: schema::Schema::new(),
            failed: None,
        }
    }

    /// Feed an arbitrary chunk.  Complete statements are parsed immediately;
    /// an unfinished string or aggregate remains buffered.
    pub fn push(&mut self, input: &[u8]) -> Result<Vec<Event>, ParseError> {
        let reserve = (input.len() / 20).min(8192);
        let mut events = Vec::with_capacity(reserve);
        self.push_into(input, &mut events)?;
        Ok(events)
    }

    /// Feed a chunk into a caller-owned event buffer.  Events completed before
    /// an error remain in `events`, which makes event/error prefixes identical
    /// regardless of chunk boundaries.  The parser is left failed after an
    /// error until [`StreamParser::reset`] is called.
    pub fn push_into(&mut self, input: &[u8], events: &mut Vec<Event>) -> Result<(), ParseError> {
        if let Some(error) = &self.failed {
            return Err(error.clone());
        }
        match self.push_inner(input, events) {
            Ok(()) => Ok(()),
            Err(error) => {
                self.failed = Some(error.clone());
                Err(error)
            }
        }
    }

    /// Finish the current document.  This also clears the parser so the same
    /// object can be reused for another document without carrying array-table
    /// indices or key namespaces across documents.
    pub fn finish(&mut self) -> Result<Vec<Event>, ParseError> {
        let mut events = Vec::new();
        self.finish_into(&mut events)?;
        Ok(events)
    }

    /// Finish the document into a caller-owned buffer.
    pub fn finish_into(&mut self, events: &mut Vec<Event>) -> Result<(), ParseError> {
        if let Some(error) = &self.failed {
            return Err(error.clone());
        }
        let result = self.finish_inner(events);
        self.reset();
        result
    }

    /// Start a fresh document.  Array-table counters deliberately restart at
    /// zero and no key namespace is shared with the previous document.
    pub fn reset(&mut self) {
        self.frame.reset();
        self.schema = schema::Schema::new();
        self.failed = None;
    }

    /// Bytes retained for the currently unfinished statement.
    pub fn retained_bytes(&self) -> usize {
        self.frame.retained_bytes()
    }

    /// Capacity of the fixed-size framing buffer.  With the shipped 48 KiB
    /// statement limit and 8 KiB feed blocks this remains below 64 KiB.
    pub fn framing_capacity_bytes(&self) -> usize {
        self.frame.capacity_bytes()
    }

    /// Approximate bytes owned by one parser stream: framing buffer capacity
    /// plus the namespace tables and fingerprint sets needed for conflicts.
    /// Returned events supplied by the caller are not included.
    pub fn state_bytes(&self) -> usize {
        self.frame
            .capacity_bytes()
            .saturating_add(self.schema.approx_bytes())
    }

    fn push_inner(&mut self, mut input: &[u8], events: &mut Vec<Event>) -> Result<(), ParseError> {
        while !input.is_empty() {
            let take = input.len().min(8 * 1024);
            self.frame.feed(&input[..take], &mut self.schema, events)?;
            input = &input[take..];
        }
        Ok(())
    }

    fn finish_inner(&mut self, events: &mut Vec<Event>) -> Result<(), ParseError> {
        self.frame.finish(&mut self.schema, events)?;
        Ok(())
    }
}
