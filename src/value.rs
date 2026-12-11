/// TOML temporal value categories.  The original spelling is retained in
/// [`DateTime::raw`] while `kind` makes local and offset values unambiguous.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DateTimeKind {
    OffsetDateTime,
    LocalDateTime,
    LocalDate,
    LocalTime,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DateTime {
    pub kind: DateTimeKind,
    pub raw: String,
}

/// Parsed TOML value.  Inline tables preserve source order.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    String(String),
    Integer(i64),
    Float(f64),
    Boolean(bool),
    DateTime(DateTime),
    Array(Vec<Value>),
    Table(Vec<(String, Value)>),
}

impl Value {
    pub fn type_name(&self) -> &'static str {
        match self {
            Self::String(_) => "string",
            Self::Integer(_) => "integer",
            Self::Float(_) => "float",
            Self::Boolean(_) => "boolean",
            Self::DateTime(value) => match value.kind {
                DateTimeKind::OffsetDateTime => "offset-date-time",
                DateTimeKind::LocalDateTime => "local-date-time",
                DateTimeKind::LocalDate => "local-date",
                DateTimeKind::LocalTime => "local-time",
            },
            Self::Array(_) => "array",
            Self::Table(_) => "table",
        }
    }
}
