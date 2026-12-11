use std::collections::HashSet;

use crate::schema::{Key, KeyText, Schema};
use crate::value::{DateTime, DateTimeKind, Value};
use crate::{ErrorKind, Event, ParseError, Path};
use smallvec::SmallVec;

const MAX_NESTING: usize = 128;

pub(crate) fn parse_statement(
    source: &[u8],
    base: u64,
    schema: &mut Schema,
    events: &mut Vec<Event>,
) -> Result<(), ParseError> {
    let mut parser = Parser {
        source,
        pos: 0,
        base,
    };
    parser.skip_hspace();
    if parser.eof() || parser.peek() == Some(b'#') {
        return Ok(());
    }

    if parser.peek() == Some(b'[') {
        parser.parse_header(schema)?;
    } else {
        parser.parse_assignment(schema, events)?;
    }

    parser.skip_hspace();
    if parser.peek() == Some(b'#') {
        parser.pos = parser.source.len();
    }
    if !parser.eof() {
        return Err(parser.syntax("unexpected characters after statement"));
    }
    Ok(())
}

struct Parser<'a> {
    source: &'a [u8],
    pos: usize,
    base: u64,
}

impl<'a> Parser<'a> {
    fn parse_basic_string(&mut self) -> Result<String, ParseError> {
        self.expect(b'"')?;
        let mut output = Vec::new();
        loop {
            match self.peek() {
                Some(b'"') => {
                    self.bump();
                    return string_from_utf8(output, self.offset());
                }
                Some(b'\\') => {
                    self.bump();
                    self.parse_escape(&mut output, false)?;
                }
                Some(b'\n' | b'\r') => {
                    return Err(self.syntax("newline in a basic string"));
                }
                Some(byte) if is_forbidden_control(byte) => {
                    return Err(self.syntax("control character in a basic string"));
                }
                Some(byte) => {
                    output.push(byte);
                    self.bump();
                }
                None => return Err(self.syntax("unterminated basic string")),
            }
        }
    }

    fn parse_literal_string(&mut self) -> Result<String, ParseError> {
        self.expect(b'\'')?;
        let start = self.pos;
        loop {
            match self.peek() {
                Some(b'\'') => {
                    let value = String::from_utf8(self.source[start..self.pos].to_vec())
                        .map_err(|_| self.syntax("invalid UTF-8 in string"))?;
                    self.bump();
                    return Ok(value);
                }
                Some(b'\n' | b'\r') => {
                    return Err(self.syntax("newline in a literal string"));
                }
                Some(byte) if is_forbidden_control(byte) => {
                    return Err(self.syntax("control character in a literal string"));
                }
                Some(_) => self.bump(),
                None => return Err(self.syntax("unterminated literal string")),
            }
        }
    }

    fn parse_multiline_basic_string(&mut self) -> Result<String, ParseError> {
        self.pos += 3;
        self.trim_initial_newline();
        let mut output = Vec::new();
        loop {
            match self.peek() {
                Some(b'"') => {
                    let run_start = self.pos;
                    let mut count = 0;
                    while self.peek() == Some(b'"') {
                        self.bump();
                        count += 1;
                    }
                    if count >= 3 {
                        if count > 5 {
                            return Err(ParseError::new(
                                ErrorKind::Syntax,
                                self.base + run_start as u64,
                                "too many consecutive quotes",
                            ));
                        }
                        output.extend(std::iter::repeat_n(b'"', count - 3));
                        return string_from_utf8(output, self.offset());
                    }
                    output.extend(std::iter::repeat_n(b'"', count));
                }
                Some(b'\\') => {
                    self.bump();
                    if self.consume_line_continuation()? {
                        continue;
                    }
                    self.parse_escape(&mut output, true)?;
                }
                Some(b'\n') => {
                    output.push(b'\n');
                    self.bump();
                }
                Some(b'\r') => {
                    self.bump();
                    if self.peek() != Some(b'\n') {
                        return Err(self.syntax("bare carriage return in multiline string"));
                    }
                    self.bump();
                    output.push(b'\n');
                }
                Some(byte) if is_forbidden_control(byte) => {
                    return Err(self.syntax("control character in multiline string"));
                }
                Some(byte) => {
                    output.push(byte);
                    self.bump();
                }
                None => return Err(self.syntax("unterminated multiline basic string")),
            }
        }
    }

    fn parse_multiline_literal_string(&mut self) -> Result<String, ParseError> {
        self.pos += 3;
        self.trim_initial_newline();
        let mut output = Vec::new();
        loop {
            match self.peek() {
                Some(b'\'') => {
                    let run_start = self.pos;
                    let mut count = 0;
                    while self.peek() == Some(b'\'') {
                        self.bump();
                        count += 1;
                    }
                    if count >= 3 {
                        if count > 5 {
                            return Err(ParseError::new(
                                ErrorKind::Syntax,
                                self.base + run_start as u64,
                                "too many consecutive quotes",
                            ));
                        }
                        output.extend(std::iter::repeat_n(b'\'', count - 3));
                        return string_from_utf8(output, self.offset());
                    }
                    output.extend(std::iter::repeat_n(b'\'', count));
                }
                Some(b'\n') => {
                    output.push(b'\n');
                    self.bump();
                }
                Some(b'\r') => {
                    self.bump();
                    if self.peek() != Some(b'\n') {
                        return Err(self.syntax("bare carriage return in multiline string"));
                    }
                    self.bump();
                    output.push(b'\n');
                }
                Some(byte) if is_forbidden_control(byte) => {
                    return Err(self.syntax("control character in multiline string"));
                }
                Some(byte) => {
                    output.push(byte);
                    self.bump();
                }
                None => return Err(self.syntax("unterminated multiline literal string")),
            }
        }
    }

    fn trim_initial_newline(&mut self) {
        if self.peek() == Some(b'\n') {
            self.bump();
        } else if self.peek() == Some(b'\r') && self.source.get(self.pos + 1) == Some(&b'\n') {
            self.pos += 2;
        }
    }

    fn consume_line_continuation(&mut self) -> Result<bool, ParseError> {
        let mut index = self.pos;
        while matches!(self.source.get(index), Some(b' ' | b'\t' | b'\r')) {
            index += 1;
        }
        if self.source.get(index) != Some(&b'\n') {
            return Ok(false);
        }
        self.pos = index + 1;
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.bump();
        }
        Ok(true)
    }

    fn parse_escape(&mut self, output: &mut Vec<u8>, multiline: bool) -> Result<(), ParseError> {
        let Some(byte) = self.peek() else {
            return Err(self.syntax("unterminated escape sequence"));
        };
        self.bump();
        match byte {
            b'b' => output.push(0x08),
            b't' => output.push(b'\t'),
            b'n' => output.push(b'\n'),
            b'f' => output.push(0x0c),
            b'r' => output.push(b'\r'),
            b'"' => output.push(b'"'),
            b'\\' => output.push(b'\\'),
            b'u' => self.parse_unicode_escape(4, output)?,
            b'U' => self.parse_unicode_escape(8, output)?,
            b'\n' | b'\r' if multiline => {
                self.pos -= 1;
                self.consume_line_continuation()?;
            }
            _ => return Err(self.syntax("invalid escape sequence")),
        }
        Ok(())
    }

    fn parse_unicode_escape(
        &mut self,
        digits: usize,
        output: &mut Vec<u8>,
    ) -> Result<(), ParseError> {
        let mut value = 0u32;
        for _ in 0..digits {
            let Some(byte) = self.peek() else {
                return Err(self.syntax("short Unicode escape"));
            };
            let Some(digit) = (byte as char).to_digit(16) else {
                return Err(self.syntax("invalid Unicode escape"));
            };
            value = value * 16 + digit;
            self.bump();
        }
        let Some(character) = char::from_u32(value) else {
            return Err(self.syntax("invalid Unicode scalar value"));
        };
        let mut buffer = [0u8; 4];
        output.extend_from_slice(character.encode_utf8(&mut buffer).as_bytes());
        Ok(())
    }

    fn parse_number_or_date(&mut self) -> Result<Value, ParseError> {
        let start = self.pos;
        if self.looks_like_date() || self.looks_like_time() {
            return self.parse_datetime();
        }
        while self.peek().is_some_and(|byte| !is_value_delimiter(byte)) {
            self.bump();
        }
        let token = std::str::from_utf8(&self.source[start..self.pos])
            .map_err(|_| self.syntax("invalid UTF-8 in numeric token"))?;
        let offset = self.base + start as u64;
        parse_numeric(token, offset)
    }

    fn looks_like_date(&self) -> bool {
        self.source.len() >= self.pos + 5
            && self.source[self.pos..self.pos + 4]
                .iter()
                .all(u8::is_ascii_digit)
            && self.source[self.pos + 4] == b'-'
    }

    fn looks_like_time(&self) -> bool {
        self.source.len() >= self.pos + 3
            && self.source[self.pos..self.pos + 2]
                .iter()
                .all(u8::is_ascii_digit)
            && self.source[self.pos + 2] == b':'
    }

    fn parse_datetime(&mut self) -> Result<Value, ParseError> {
        let start = self.pos;
        let mut kind;
        if self.looks_like_date() {
            let (year, month, day) = self.parse_date_parts()?;
            if !valid_date(year, month, day) {
                return Err(ParseError::new(
                    ErrorKind::InvalidValue,
                    self.base + start as u64,
                    "invalid calendar date",
                ));
            }
            let separator = matches!(self.peek(), Some(b'T' | b't'))
                || (self.peek() == Some(b' ')
                    && self
                        .source
                        .get(self.pos + 1)
                        .is_some_and(u8::is_ascii_digit));
            if separator {
                self.bump();
                self.parse_time_parts()?;
                kind = DateTimeKind::LocalDateTime;
                if let Some(offset_kind) = self.parse_offset()? {
                    kind = offset_kind;
                }
            } else {
                kind = DateTimeKind::LocalDate;
            }
        } else {
            self.parse_time_parts()?;
            kind = DateTimeKind::LocalTime;
        }
        self.require_value_boundary()?;
        if kind == DateTimeKind::LocalDate {
            kind = DateTimeKind::LocalDate;
        }
        let raw = String::from_utf8(self.source[start..self.pos].to_vec())
            .map_err(|_| self.syntax("invalid UTF-8 in date-time"))?;
        Ok(Value::DateTime(DateTime { kind, raw }))
    }

    fn parse_date_parts(&mut self) -> Result<(u32, u32, u32), ParseError> {
        let year = self.take_digits(4)?;
        self.expect(b'-')?;
        let month = self.take_digits(2)?;
        self.expect(b'-')?;
        let day = self.take_digits(2)?;
        Ok((year, month, day))
    }

    fn parse_time_parts(&mut self) -> Result<(), ParseError> {
        let hour = self.take_digits(2)?;
        self.expect(b':')?;
        let minute = self.take_digits(2)?;
        self.expect(b':')?;
        let second = self.take_digits(2)?;
        if hour > 23 || minute > 59 || second > 60 {
            return Err(ParseError::new(
                ErrorKind::InvalidValue,
                self.offset(),
                "invalid time",
            ));
        }
        if self.peek() == Some(b'.') {
            self.bump();
            let fraction_start = self.pos;
            while self.peek().is_some_and(|byte| byte.is_ascii_digit()) {
                self.bump();
            }
            if self.pos == fraction_start {
                return Err(self.syntax("fractional seconds require at least one digit"));
            }
        }
        Ok(())
    }

    fn parse_offset(&mut self) -> Result<Option<DateTimeKind>, ParseError> {
        match self.peek() {
            Some(b'Z' | b'z') => {
                self.bump();
                Ok(Some(DateTimeKind::OffsetDateTime))
            }
            Some(b'+' | b'-') => {
                self.bump();
                let hour = self.take_digits(2)?;
                self.expect(b':')?;
                let minute = self.take_digits(2)?;
                if hour > 23 || minute > 59 {
                    return Err(ParseError::new(
                        ErrorKind::InvalidValue,
                        self.offset(),
                        "invalid UTC offset",
                    ));
                }
                Ok(Some(DateTimeKind::OffsetDateTime))
            }
            _ => Ok(None),
        }
    }

    fn take_digits(&mut self, count: usize) -> Result<u32, ParseError> {
        let mut value = 0u32;
        for _ in 0..count {
            let Some(byte) = self.peek() else {
                return Err(self.syntax("incomplete date or time"));
            };
            if !byte.is_ascii_digit() {
                return Err(self.syntax("expected a decimal digit"));
            }
            value = value * 10 + u32::from(byte - b'0');
            self.bump();
        }
        Ok(value)
    }

    fn parse_header(&mut self, schema: &mut Schema) -> Result<(), ParseError> {
        self.bump();
        let array = self.peek() == Some(b'[');
        if array {
            self.bump();
        }
        self.skip_hspace();
        let keys = self.parse_dotted_key()?;
        self.skip_hspace();
        if array {
            self.expect(b']')?;
            self.expect(b']')?;
        } else {
            self.expect(b']')?;
        }
        schema.enter_header(&keys, array)
    }

    fn parse_assignment(
        &mut self,
        schema: &mut Schema,
        events: &mut Vec<Event>,
    ) -> Result<(), ParseError> {
        let keys = self.parse_dotted_key()?;
        self.skip_hspace();
        self.expect(b'=')?;
        self.skip_hspace();
        let start = self.offset();
        let value = self.parse_value(0)?;
        let end = self.offset();

        self.skip_hspace();
        if self.peek() == Some(b'#') {
            self.pos = self.source.len();
        }
        if !self.eof() {
            return Err(self.syntax("unexpected characters after value"));
        }

        let path = schema.assign(&keys)?;
        events.push(Event {
            start,
            end,
            path: Path(path),
            value,
        });
        Ok(())
    }

    fn parse_dotted_key(&mut self) -> Result<SmallVec<[Key<'a>; 4]>, ParseError> {
        let mut keys = SmallVec::new();
        loop {
            self.skip_hspace();
            let offset = self.offset();
            let text = self.parse_single_key()?;
            keys.push(Key { text, offset });
            self.skip_hspace();
            if self.peek() != Some(b'.') {
                break;
            }
            self.bump();
        }
        if keys.is_empty() {
            return Err(self.syntax("expected a key"));
        }
        Ok(keys)
    }

    fn parse_single_key(&mut self) -> Result<KeyText<'a>, ParseError> {
        match self.peek() {
            Some(b'"') => self.parse_basic_string().map(KeyText::Owned),
            Some(b'\'') => self.parse_literal_string().map(KeyText::Owned),
            Some(byte) if is_bare_key(byte) => {
                let start = self.pos;
                while self.peek().is_some_and(is_bare_key) {
                    self.bump();
                }
                let text = std::str::from_utf8(&self.source[start..self.pos])
                    .expect("bare keys are ASCII");
                Ok(KeyText::Borrowed(text))
            }
            _ => Err(self.syntax("expected a bare or quoted key")),
        }
    }

    fn parse_value(&mut self, depth: usize) -> Result<Value, ParseError> {
        if depth > MAX_NESTING {
            return Err(ParseError::new(
                ErrorKind::LimitExceeded,
                self.offset(),
                "maximum value nesting exceeded",
            ));
        }
        match self.peek() {
            Some(b'"') => {
                if self.starts_with(b"\"\"\"") {
                    self.parse_multiline_basic_string().map(Value::String)
                } else {
                    self.parse_basic_string().map(Value::String)
                }
            }
            Some(b'\'') => {
                if self.starts_with(b"'''") {
                    self.parse_multiline_literal_string().map(Value::String)
                } else {
                    self.parse_literal_string().map(Value::String)
                }
            }
            Some(b'[') => self.parse_array(depth),
            Some(b'{') => self.parse_inline_table(depth),
            Some(b't') if self.starts_with(b"true") => {
                self.pos += 4;
                self.require_value_boundary()?;
                Ok(Value::Boolean(true))
            }
            Some(b'f') if self.starts_with(b"false") => {
                self.pos += 5;
                self.require_value_boundary()?;
                Ok(Value::Boolean(false))
            }
            Some(b'+') | Some(b'-') | Some(b'0'..=b'9') => self.parse_number_or_date(),
            None => Err(self.syntax("expected a value")),
            _ => Err(self.syntax("invalid value")),
        }
    }

    fn parse_array(&mut self, depth: usize) -> Result<Value, ParseError> {
        self.expect(b'[')?;
        let mut values = Vec::new();
        self.skip_array_space();
        if self.peek() == Some(b']') {
            self.bump();
            return Ok(Value::Array(values));
        }
        loop {
            values.push(self.parse_value(depth + 1)?);
            self.skip_array_space();
            match self.peek() {
                Some(b',') => {
                    self.bump();
                    self.skip_array_space();
                    if self.peek() == Some(b']') {
                        self.bump();
                        break;
                    }
                }
                Some(b']') => {
                    self.bump();
                    break;
                }
                _ => return Err(self.syntax("expected `,` or `]` in array")),
            }
        }
        Ok(Value::Array(values))
    }

    fn parse_inline_table(&mut self, depth: usize) -> Result<Value, ParseError> {
        self.expect(b'{')?;
        self.skip_hspace();
        if self.peek() == Some(b'}') {
            self.bump();
            return Ok(Value::Table(Vec::new()));
        }
        let mut fields = Vec::new();
        let mut assigned = HashSet::new();
        loop {
            let keys = self.parse_dotted_key()?;
            self.skip_hspace();
            self.expect(b'=')?;
            self.skip_hspace();
            let value = self.parse_value(depth + 1)?;
            insert_inline(&mut fields, &keys, value, &mut assigned)?;
            self.skip_hspace();
            match self.peek() {
                Some(b',') => {
                    self.bump();
                    self.skip_hspace();
                    if self.peek() == Some(b'}') {
                        return Err(self.syntax("trailing comma in inline table"));
                    }
                }
                Some(b'}') => {
                    self.bump();
                    break;
                }
                _ => return Err(self.syntax("expected `,` or `}` in inline table")),
            }
        }
        Ok(Value::Table(fields))
    }

    fn skip_hspace(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\r')) {
            self.bump();
        }
    }

    fn skip_array_space(&mut self) {
        loop {
            match self.peek() {
                Some(b' ' | b'\t' | b'\r' | b'\n') => {
                    self.bump();
                }
                Some(b'#') => {
                    while self.peek().is_some_and(|byte| byte != b'\n') {
                        self.bump();
                    }
                }
                _ => break,
            }
        }
    }

    fn require_value_boundary(&self) -> Result<(), ParseError> {
        match self.peek() {
            None | Some(b' ' | b'\t' | b'\r' | b'\n' | b',' | b']' | b'}' | b'#') => Ok(()),
            _ => Err(self.syntax("invalid character after value")),
        }
    }

    fn starts_with(&self, text: &[u8]) -> bool {
        self.source[self.pos..].starts_with(text)
    }

    fn expect(&mut self, byte: u8) -> Result<(), ParseError> {
        if self.peek() == Some(byte) {
            self.bump();
            Ok(())
        } else {
            Err(self.syntax(format!("expected `{}`", byte as char)))
        }
    }

    fn peek(&self) -> Option<u8> {
        self.source.get(self.pos).copied()
    }

    fn bump(&mut self) {
        self.pos += 1;
    }

    fn eof(&self) -> bool {
        self.pos >= self.source.len()
    }

    fn offset(&self) -> u64 {
        self.base + self.pos as u64
    }

    fn syntax(&self, message: impl Into<String>) -> ParseError {
        ParseError::new(ErrorKind::Syntax, self.offset(), message)
    }
}

fn is_bare_key(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'-'
}

fn is_forbidden_control(byte: u8) -> bool {
    (byte < 0x20 && byte != b'\t' && byte != b'\n' && byte != b'\r') || byte == 0x7f
}

fn string_from_utf8(bytes: Vec<u8>, offset: u64) -> Result<String, ParseError> {
    String::from_utf8(bytes)
        .map_err(|_| ParseError::new(ErrorKind::Syntax, offset, "invalid UTF-8 in string"))
}

fn is_value_delimiter(byte: u8) -> bool {
    matches!(
        byte,
        b' ' | b'\t' | b'\r' | b'\n' | b',' | b']' | b'}' | b'#'
    )
}

fn parse_numeric(token: &str, offset: u64) -> Result<Value, ParseError> {
    match token {
        "inf" | "+inf" => return Ok(Value::Float(f64::INFINITY)),
        "-inf" => return Ok(Value::Float(f64::NEG_INFINITY)),
        "nan" | "+nan" => return Ok(Value::Float(f64::NAN)),
        "-nan" => return Ok(Value::Float(-f64::NAN)),
        _ => {}
    }

    let unsigned = token.strip_prefix(['+', '-']).unwrap_or(token);
    let prefixed_integer =
        unsigned.starts_with("0x") || unsigned.starts_with("0o") || unsigned.starts_with("0b");
    if prefixed_integer {
        parse_integer(token, offset).map(Value::Integer)
    } else if token.contains(['.', 'e', 'E']) {
        parse_float(token, offset).map(Value::Float)
    } else {
        parse_integer(token, offset).map(Value::Integer)
    }
}

fn parse_integer(token: &str, offset: u64) -> Result<i64, ParseError> {
    let (negative, unsigned) = match token.as_bytes().first() {
        Some(b'+') => (false, &token[1..]),
        Some(b'-') => (true, &token[1..]),
        _ => (false, token),
    };
    if unsigned.is_empty() {
        return Err(invalid_number(offset, "missing digits"));
    }

    let prefixed =
        unsigned.starts_with("0x") || unsigned.starts_with("0o") || unsigned.starts_with("0b");
    if prefixed {
        if token.starts_with(['+', '-']) {
            return Err(invalid_number(
                offset,
                "prefixed integers cannot have a sign",
            ));
        }
        let (radix, digits) = match &unsigned[..2] {
            "0x" => (16, &unsigned[2..]),
            "0o" => (8, &unsigned[2..]),
            "0b" => (2, &unsigned[2..]),
            _ => unreachable!(),
        };
        if !valid_digit_run(digits, radix) {
            return Err(invalid_number(offset, "invalid prefixed integer"));
        }
        let clean: String;
        let parseable = if digits.contains('_') {
            clean = digits.chars().filter(|ch| *ch != '_').collect();
            clean.as_str()
        } else {
            digits
        };
        let value = u64::from_str_radix(parseable, radix)
            .map_err(|_| invalid_number(offset, "integer out of range"))?;
        return i64::try_from(value).map_err(|_| invalid_number(offset, "integer out of range"));
    }

    if !valid_digit_run(unsigned, 10) {
        return Err(invalid_number(offset, "invalid decimal integer"));
    }
    let clean: String;
    let parseable = if unsigned.contains('_') {
        clean = unsigned.chars().filter(|ch| *ch != '_').collect();
        clean.as_str()
    } else {
        unsigned
    };
    if parseable.len() > 1 && parseable.starts_with('0') {
        return Err(invalid_number(offset, "leading zero in integer"));
    }
    let magnitude = parseable
        .parse::<u64>()
        .map_err(|_| invalid_number(offset, "integer out of range"))?;
    if negative {
        if magnitude == (1u64 << 63) {
            Ok(i64::MIN)
        } else if magnitude <= i64::MAX as u64 {
            Ok(-(magnitude as i64))
        } else {
            Err(invalid_number(offset, "integer out of range"))
        }
    } else if magnitude <= i64::MAX as u64 {
        Ok(magnitude as i64)
    } else {
        Err(invalid_number(offset, "integer out of range"))
    }
}

fn parse_float(token: &str, offset: u64) -> Result<f64, ParseError> {
    let unsigned = token.strip_prefix(['+', '-']).unwrap_or(token);
    let mut parts = unsigned.split(['e', 'E']);
    let mantissa = parts.next().unwrap_or_default();
    let exponent = parts.next();
    if parts.next().is_some() {
        return Err(invalid_number(offset, "multiple exponents"));
    }

    let mut mantissa_parts = mantissa.split('.');
    let integer = mantissa_parts.next().unwrap_or_default();
    let fraction = mantissa_parts.next();
    if mantissa_parts.next().is_some() {
        return Err(invalid_number(offset, "multiple decimal points"));
    }
    if !valid_digit_run(integer, 10) {
        return Err(invalid_number(offset, "invalid float integer part"));
    }
    let integer_clean: String = integer.chars().filter(|ch| *ch != '_').collect();
    if integer_clean.len() > 1 && integer_clean.starts_with('0') {
        return Err(invalid_number(offset, "leading zero in float"));
    }
    if let Some(fraction) = fraction {
        if !valid_digit_run(fraction, 10) {
            return Err(invalid_number(offset, "invalid float fraction"));
        }
    }
    let mut has_exponent = false;
    if let Some(exponent) = exponent {
        has_exponent = true;
        let digits = exponent.strip_prefix(['+', '-']).unwrap_or(exponent);
        if !valid_digit_run(digits, 10) {
            return Err(invalid_number(offset, "invalid float exponent"));
        }
    }
    if fraction.is_none() && !has_exponent {
        return Err(invalid_number(offset, "invalid float"));
    }

    let clean: String;
    let parseable = if token.contains('_') {
        clean = token.chars().filter(|ch| *ch != '_').collect();
        clean.as_str()
    } else {
        token
    };
    let value = parseable
        .parse::<f64>()
        .map_err(|_| invalid_number(offset, "invalid float"))?;
    if value.is_infinite() {
        return Err(invalid_number(offset, "float out of range"));
    }
    Ok(value)
}

fn valid_digit_run(text: &str, radix: u32) -> bool {
    if text.is_empty() || text.starts_with('_') || text.ends_with('_') || text.contains("__") {
        return false;
    }
    text.chars().all(|ch| ch == '_' || ch.is_digit(radix))
}

fn invalid_number(offset: u64, message: &str) -> ParseError {
    ParseError::new(ErrorKind::InvalidValue, offset, message)
}

fn valid_date(year: u32, month: u32, day: u32) -> bool {
    if !(1..=12).contains(&month) || day == 0 {
        return false;
    }
    let leap = year.is_multiple_of(4) && (!year.is_multiple_of(100) || year.is_multiple_of(400));
    let maximum = match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if leap => 29,
        2 => 28,
        _ => return false,
    };
    day <= maximum
}

fn insert_inline(
    fields: &mut Vec<(String, Value)>,
    keys: &[Key<'_>],
    value: Value,
    assigned: &mut HashSet<Vec<String>>,
) -> Result<(), ParseError> {
    let (last, parents) = keys.split_last().expect("inline key path is not empty");
    let mut current = fields;
    let mut path = Vec::with_capacity(keys.len());
    for key in parents {
        let key_text = key.text.as_str();
        path.push(key_text.to_owned());
        let index = match current.iter().position(|(name, _)| name == key_text) {
            Some(index) => index,
            None => {
                current.push((key_text.to_owned(), Value::Table(Vec::new())));
                current.len() - 1
            }
        };
        if assigned.contains(&path) {
            return Err(ParseError::new(
                ErrorKind::DuplicateKey,
                key.offset,
                format!("inline table `{key_text}` cannot be extended"),
            ));
        }
        current = match &mut current[index].1 {
            Value::Table(nested) => nested,
            _ => {
                return Err(ParseError::new(
                    ErrorKind::DuplicateKey,
                    key.offset,
                    format!("inline key `{key_text}` is already a value"),
                ));
            }
        };
    }
    let last_text = last.text.as_str();
    path.push(last_text.to_owned());
    if current.iter().any(|(name, _)| name == last_text) {
        return Err(ParseError::new(
            ErrorKind::DuplicateKey,
            last.offset,
            format!("duplicate inline key `{last_text}`"),
        ));
    }
    current.push((last_text.to_owned(), value));
    assigned.insert(path);
    Ok(())
}
