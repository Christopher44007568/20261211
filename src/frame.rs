use crate::parser;
use crate::schema::Schema;
use crate::{ErrorKind, Event, ParseError, MAX_PENDING_BYTES};

#[derive(Clone, Copy, Debug)]
enum State {
    Normal,
    Probe { quote: u8, count: u8 },
    Basic,
    Literal,
    MlBasic,
    MlLiteral,
    MlQuotes { literal: bool, count: u8 },
    Comment,
}

pub(crate) struct Framer {
    buffer: Vec<u8>,
    /// Absolute offset of `buffer[0]`.
    base: u64,
    /// Start of the current statement in `buffer`.
    start: usize,
    /// Next byte that has not been classified.
    scan: usize,
    state: State,
    depth: usize,
}

impl Framer {
    pub(crate) fn new() -> Self {
        Self {
            buffer: Vec::with_capacity(MAX_PENDING_BYTES + 8 * 1024),
            base: 0,
            start: 0,
            scan: 0,
            state: State::Normal,
            depth: 0,
        }
    }

    pub(crate) fn reset(&mut self) {
        self.buffer.clear();
        self.base = 0;
        self.start = 0;
        self.scan = 0;
        self.state = State::Normal;
        self.depth = 0;
    }

    pub(crate) fn retained_bytes(&self) -> usize {
        self.buffer.len() - self.start
    }

    pub(crate) fn capacity_bytes(&self) -> usize {
        self.buffer.capacity()
    }

    pub(crate) fn feed(
        &mut self,
        input: &[u8],
        schema: &mut Schema,
        events: &mut Vec<Event>,
    ) -> Result<(), ParseError> {
        self.compact();
        self.buffer.extend_from_slice(input);

        while let Some(newline) = self.scan_for_boundary()? {
            if newline - self.start > MAX_PENDING_BYTES {
                return Err(self.limit_error());
            }
            self.parse_range(self.start, newline, schema, events)?;
            self.start = newline + 1;
            self.scan = self.start;
            self.state = State::Normal;
            self.depth = 0;
        }

        self.compact();
        if self.buffer.len() - self.start > MAX_PENDING_BYTES {
            return Err(self.limit_error());
        }
        Ok(())
    }

    pub(crate) fn finish(
        &mut self,
        schema: &mut Schema,
        events: &mut Vec<Event>,
    ) -> Result<(), ParseError> {
        let end = self.buffer.len();
        if end - self.start > MAX_PENDING_BYTES {
            return Err(self.limit_error());
        }
        if self.start < end {
            self.parse_range(self.start, end, schema, events)?;
        }
        Ok(())
    }

    fn scan_for_boundary(&mut self) -> Result<Option<usize>, ParseError> {
        loop {
            let Some(byte) = self.buffer.get(self.scan).copied() else {
                return Ok(None);
            };
            let offset = self.base + self.scan as u64;
            match self.state {
                State::Normal => match byte {
                    b'#' => {
                        self.scan += 1;
                        self.state = State::Comment;
                    }
                    b'"' | b'\'' => {
                        self.scan += 1;
                        self.state = State::Probe {
                            quote: byte,
                            count: 1,
                        };
                    }
                    b'[' => {
                        self.scan += 1;
                        self.depth += 1;
                    }
                    b']' => {
                        self.scan += 1;
                        self.depth = self.depth.saturating_sub(1);
                    }
                    b'\n' if self.depth == 0 => return Ok(Some(self.scan)),
                    _ => self.scan += 1,
                },
                State::Probe { quote, count } if byte == quote => {
                    self.scan += 1;
                    if count >= 2 {
                        self.state = if quote == b'"' {
                            State::MlBasic
                        } else {
                            State::MlLiteral
                        };
                    } else {
                        self.state = State::Probe {
                            quote,
                            count: count + 1,
                        };
                    }
                }
                State::Probe { quote, count } => {
                    if count == 1 && (byte == b'\n' || byte == b'\r') {
                        return Err(ParseError::new(
                            ErrorKind::Syntax,
                            offset,
                            "newline in a single-line string",
                        ));
                    }
                    self.state = if count == 2 {
                        State::Normal
                    } else if count == 1 {
                        if quote == b'"' {
                            State::Basic
                        } else {
                            State::Literal
                        }
                    } else {
                        unreachable!("quote probes only contain one or two quote characters")
                    };
                }
                State::Basic => match byte {
                    b'"' => {
                        self.scan += 1;
                        self.state = State::Normal;
                    }
                    b'\\' => {
                        // Keep the backslash as the current scan position when
                        // the escaped byte has not arrived yet.  When both bytes
                        // are present, skip the complete escape pair so an
                        // escaped quote cannot close the lexical string.
                        if self.scan + 1 >= self.buffer.len() {
                            return Ok(None);
                        }
                        self.scan += 2;
                    }
                    b'\n' | b'\r' => {
                        return Err(ParseError::new(
                            ErrorKind::Syntax,
                            offset,
                            "newline in a basic string",
                        ));
                    }
                    _ => self.scan += 1,
                },
                State::Literal => match byte {
                    b'\'' => {
                        self.scan += 1;
                        self.state = State::Normal;
                    }
                    b'\n' | b'\r' => {
                        return Err(ParseError::new(
                            ErrorKind::Syntax,
                            offset,
                            "newline in a literal string",
                        ));
                    }
                    _ => self.scan += 1,
                },
                State::MlBasic => match byte {
                    b'"' => {
                        self.scan += 1;
                        self.state = State::MlQuotes {
                            literal: false,
                            count: 1,
                        };
                    }
                    b'\\' => {
                        if self.scan + 1 >= self.buffer.len() {
                            return Ok(None);
                        }
                        self.scan += 2;
                    }
                    _ => self.scan += 1,
                },
                State::MlLiteral => match byte {
                    b'\'' => {
                        self.scan += 1;
                        self.state = State::MlQuotes {
                            literal: true,
                            count: 1,
                        };
                    }
                    _ => self.scan += 1,
                },
                State::MlQuotes { literal, count } => {
                    let quote = if literal { b'\'' } else { b'"' };
                    if byte == quote {
                        self.scan += 1;
                        self.state = State::MlQuotes {
                            literal,
                            count: count.saturating_add(1),
                        };
                    } else if count >= 3 {
                        self.state = State::Normal;
                    } else {
                        self.state = if literal {
                            State::MlLiteral
                        } else {
                            State::MlBasic
                        };
                    }
                }
                State::Comment => {
                    if byte == b'\n' {
                        self.state = State::Normal;
                        if self.depth == 0 {
                            return Ok(Some(self.scan));
                        }
                    }
                    self.scan += 1;
                }
            }
        }
    }

    fn parse_range(
        &mut self,
        start: usize,
        end: usize,
        schema: &mut Schema,
        events: &mut Vec<Event>,
    ) -> Result<(), ParseError> {
        parser::parse_statement(
            &self.buffer[start..end],
            self.base + start as u64,
            schema,
            events,
        )
    }

    fn compact(&mut self) {
        if self.start == 0 {
            return;
        }
        self.buffer.drain(..self.start);
        self.base += self.start as u64;
        self.scan -= self.start;
        self.start = 0;
    }

    fn limit_error(&self) -> ParseError {
        ParseError::new(
            ErrorKind::LimitExceeded,
            self.base + self.start as u64 + MAX_PENDING_BYTES as u64,
            "unfinished TOML statement exceeds the 48 KiB framing budget",
        )
    }
}
