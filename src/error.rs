use std::fmt;

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ErrorKind {
    Syntax,
    InvalidValue,
    DuplicateKey,
    TableConflict,
    LimitExceeded,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ParseError {
    pub kind: ErrorKind,
    /// Absolute byte offset of the error or conflict.
    pub offset: u64,
    pub message: String,
}

impl ParseError {
    pub(crate) fn new(kind: ErrorKind, offset: u64, message: impl Into<String>) -> Self {
        Self {
            kind,
            offset,
            message: message.into(),
        }
    }
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{:?} at byte {}: {}",
            self.kind, self.offset, self.message
        )
    }
}

impl std::error::Error for ParseError {}
