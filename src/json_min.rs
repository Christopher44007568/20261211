//! Small strict-ish JSON parser for command-line records.
//!
//! The statistical core does not depend on a JSON library. This parser supports
//! the ordinary JSON subset used by JSONL input and also accepts the common
//! non-standard `NaN`/`Infinity` tokens as numbers.

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<JsonValue>),
    Object(Vec<(String, JsonValue)>),
}

impl JsonValue {
    pub fn get(&self, key: &str) -> Option<&JsonValue> {
        if let JsonValue::Object(entries) = self {
            entries
                .iter()
                .find_map(|(k, value)| (k == key).then_some(value))
        } else {
            None
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            JsonValue::Number(value) => Some(*value),
            JsonValue::String(text) => text.trim().parse().ok(),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&Vec<JsonValue>> {
        if let JsonValue::Array(values) = self {
            Some(values)
        } else {
            None
        }
    }
}

pub fn parse(input: &str) -> Result<JsonValue, String> {
    let mut parser = Parser {
        chars: input.chars().collect(),
        index: 0,
    };
    parser.skip_whitespace();
    let value = parser.parse_value()?;
    parser.skip_whitespace();
    if parser.index != parser.chars.len() {
        return Err(format!("unexpected trailing character at {}", parser.index));
    }
    Ok(value)
}

struct Parser {
    chars: Vec<char>,
    index: usize,
}

impl Parser {
    fn peek(&self) -> Option<char> {
        self.chars.get(self.index).copied()
    }

    fn next(&mut self) -> Option<char> {
        let value = self.peek();
        if value.is_some() {
            self.index += 1;
        }
        value
    }

    fn skip_whitespace(&mut self) {
        while let Some(ch) = self.peek() {
            if ch.is_whitespace() {
                self.index += 1;
            } else {
                break;
            }
        }
    }

    fn expect(&mut self, expected: char) -> Result<(), String> {
        match self.next() {
            Some(ch) if ch == expected => Ok(()),
            Some(ch) => Err(format!(
                "expected '{expected}' but found '{ch}' at {}",
                self.index
            )),
            None => Err(format!("expected '{expected}' at end of input")),
        }
    }

    fn parse_value(&mut self) -> Result<JsonValue, String> {
        self.skip_whitespace();
        match self.peek() {
            Some('{') => self.parse_object(),
            Some('[') => self.parse_array(),
            Some('"') => Ok(JsonValue::String(self.parse_string()?)),
            Some('t') | Some('f') => self.parse_bool(),
            Some('n') => self.parse_null(),
            Some('N') => self.parse_nan_or_infinity(),
            Some('I') => self.parse_nan_or_infinity(),
            Some(ch) if ch == '-' || ch.is_ascii_digit() => self.parse_number(),
            Some(ch) => Err(format!("unexpected character '{ch}' at {}", self.index)),
            None => Err("unexpected end of JSON input".into()),
        }
    }

    fn parse_object(&mut self) -> Result<JsonValue, String> {
        self.expect('{')?;
        let mut entries = Vec::new();
        self.skip_whitespace();
        if self.peek() == Some('}') {
            self.next();
            return Ok(JsonValue::Object(entries));
        }
        loop {
            self.skip_whitespace();
            let key = self.parse_string()?;
            self.skip_whitespace();
            self.expect(':')?;
            let value = self.parse_value()?;
            entries.push((key, value));
            self.skip_whitespace();
            match self.next() {
                Some(',') => continue,
                Some('}') => break,
                Some(ch) => return Err(format!("expected ',' or '}}' but found '{ch}'")),
                None => return Err("unterminated object".into()),
            }
        }
        Ok(JsonValue::Object(entries))
    }

    fn parse_array(&mut self) -> Result<JsonValue, String> {
        self.expect('[')?;
        let mut values = Vec::new();
        self.skip_whitespace();
        if self.peek() == Some(']') {
            self.next();
            return Ok(JsonValue::Array(values));
        }
        loop {
            values.push(self.parse_value()?);
            self.skip_whitespace();
            match self.next() {
                Some(',') => continue,
                Some(']') => break,
                Some(ch) => return Err(format!("expected ',' or ']' but found '{ch}'")),
                None => return Err("unterminated array".into()),
            }
        }
        Ok(JsonValue::Array(values))
    }

    fn parse_string(&mut self) -> Result<String, String> {
        self.expect('"')?;
        let mut result = String::new();
        while let Some(ch) = self.next() {
            match ch {
                '"' => return Ok(result),
                '\\' => match self.next() {
                    Some('"') => result.push('"'),
                    Some('\\') => result.push('\\'),
                    Some('/') => result.push('/'),
                    Some('b') => result.push('\u{0008}'),
                    Some('f') => result.push('\u{000C}'),
                    Some('n') => result.push('\n'),
                    Some('r') => result.push('\r'),
                    Some('t') => result.push('\t'),
                    Some('u') => {
                        let code = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&code) {
                            if self.next() != Some('\\') || self.next() != Some('u') {
                                return Err("invalid UTF-16 surrogate pair".into());
                            }
                            let low = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&low) {
                                return Err("invalid low surrogate".into());
                            }
                            let high = code - 0xD800;
                            let low = low - 0xDC00;
                            let codepoint = 0x1_0000 + ((high << 10) | low);
                            if let Some(character) = char::from_u32(codepoint) {
                                result.push(character);
                            }
                        } else if let Some(character) = char::from_u32(code) {
                            result.push(character);
                        }
                    }
                    Some(other) => return Err(format!("invalid string escape \\{other}")),
                    None => return Err("unterminated string escape".into()),
                },
                other => result.push(other),
            }
        }
        Err("unterminated string".into())
    }

    fn parse_hex4(&mut self) -> Result<u32, String> {
        let mut value = 0_u32;
        for _ in 0..4 {
            let ch = self.next().ok_or("expected four hex digits")?;
            let digit = ch.to_digit(16).ok_or(format!("invalid hex digit '{ch}'"))?;
            value = value * 16 + digit;
        }
        Ok(value)
    }

    fn parse_bool(&mut self) -> Result<JsonValue, String> {
        if self.consume_literal("true") {
            Ok(JsonValue::Bool(true))
        } else if self.consume_literal("false") {
            Ok(JsonValue::Bool(false))
        } else {
            Err(format!("invalid literal at {}", self.index))
        }
    }

    fn parse_null(&mut self) -> Result<JsonValue, String> {
        if self.consume_literal("null") {
            Ok(JsonValue::Null)
        } else {
            Err(format!("invalid literal at {}", self.index))
        }
    }

    fn parse_nan_or_infinity(&mut self) -> Result<JsonValue, String> {
        if self.consume_literal("NaN") {
            return Ok(JsonValue::Number(f64::NAN));
        }
        if self.consume_literal("Infinity") {
            return Ok(JsonValue::Number(f64::INFINITY));
        }
        Err(format!("invalid numeric literal at {}", self.index))
    }

    fn consume_literal(&mut self, literal: &str) -> bool {
        let start = self.index;
        for expected in literal.chars() {
            if self.next() != Some(expected) {
                self.index = start;
                return false;
            }
        }
        true
    }

    fn parse_number(&mut self) -> Result<JsonValue, String> {
        let start = self.index;
        if self.peek() == Some('-') {
            self.next();
        }
        while let Some(ch) = self.peek() {
            if ch.is_ascii_digit() || ch == '.' || ch == 'e' || ch == 'E' || ch == '+' || ch == '-'
            {
                self.next();
            } else {
                break;
            }
        }
        let text: String = self.chars[start..self.index].iter().collect();
        text.parse::<f64>()
            .map(JsonValue::Number)
            .map_err(|_| format!("invalid number '{text}' at {start}"))
    }
}
