use std::env;
use std::fs::File;
use std::io::{self, Read, Write};
use std::process::ExitCode;

use toml_stream::{Event, ParseError, PathSegment, StreamParser, Value};

enum CliError {
    Io(io::Error),
    Parse(ParseError),
}

impl From<io::Error> for CliError {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

impl From<ParseError> for CliError {
    fn from(error: ParseError) -> Self {
        Self::Parse(error)
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut chunk_size = 64 * 1024usize;
    let mut path = None;
    let mut json_array = false;

    let mut index = 0;
    if args.first().is_some_and(|value| value == "parse") {
        index = 1;
    }
    while index < args.len() {
        let arg = args[index].clone();
        if arg == "--chunk-size" {
            index += 1;
            let Some(value) = args.get(index) else {
                eprintln!("missing value for --chunk-size");
                return ExitCode::from(64);
            };
            chunk_size = match value.parse() {
                Ok(value) if value >= 1 => value,
                _ => {
                    eprintln!("invalid --chunk-size: {value}");
                    return ExitCode::from(64);
                }
            };
        } else if let Some(value) = arg.strip_prefix("--chunk-size=") {
            chunk_size = match value.parse() {
                Ok(value) if value >= 1 => value,
                _ => {
                    eprintln!("invalid --chunk-size: {value}");
                    return ExitCode::from(64);
                }
            };
        } else if arg == "--json" {
            json_array = true;
        } else if arg == "--help" || arg == "-h" {
            print_help();
            return ExitCode::SUCCESS;
        } else if arg.starts_with('-') {
            eprintln!("unknown option: {arg}");
            print_help();
            return ExitCode::from(64);
        } else {
            path = Some(arg);
        }
        index += 1;
    }

    let input: Box<dyn Read> = match path {
        Some(path) => match File::open(&path) {
            Ok(file) => Box::new(file),
            Err(error) => {
                eprintln!("cannot open {path}: {error}");
                return ExitCode::from(74);
            }
        },
        None => Box::new(io::stdin()),
    };

    let mut reader = io::BufReader::new(input);
    let mut chunk = vec![0u8; chunk_size];
    let mut parser = StreamParser::new();
    let mut stdout = io::stdout().lock();
    let mut pending = Vec::new();
    let mut first_array_event = true;

    if json_array {
        if let Err(error) = stdout.write_all(b"[") {
            eprintln!("write failed: {error}");
            return ExitCode::from(1);
        }
    }

    let result = run(
        &mut reader,
        &mut chunk,
        &mut parser,
        &mut pending,
        &mut stdout,
        json_array,
        &mut first_array_event,
    );

    if json_array {
        if let Err(error) = stdout.write_all(b"]\n") {
            eprintln!("write failed: {error}");
            return ExitCode::from(1);
        }
    }

    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(CliError::Io(error)) => {
            eprintln!("input/output error: {error}");
            ExitCode::from(1)
        }
        Err(CliError::Parse(error)) => {
            write_error(&error);
            ExitCode::from(2)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run<R: Read>(
    reader: &mut R,
    chunk: &mut [u8],
    parser: &mut StreamParser,
    pending: &mut Vec<Event>,
    stdout: &mut impl Write,
    json_array: bool,
    first_array_event: &mut bool,
) -> Result<(), CliError> {
    loop {
        let read = reader.read(chunk)?;
        if read == 0 {
            break;
        }
        pending.clear();
        match parser.push_into(&chunk[..read], pending) {
            Ok(()) => emit_events(pending, stdout, json_array, first_array_event)?,
            Err(error) => {
                emit_events(pending, stdout, json_array, first_array_event)?;
                return Err(CliError::Parse(error));
            }
        }
    }

    pending.clear();
    parser.finish_into(pending)?;
    emit_events(pending, stdout, json_array, first_array_event)?;
    Ok(())
}

fn emit_events(
    events: &[Event],
    stdout: &mut impl Write,
    json_array: bool,
    first_array_event: &mut bool,
) -> io::Result<()> {
    for event in events {
        if json_array {
            if !*first_array_event {
                stdout.write_all(b",")?;
            }
            *first_array_event = false;
            stdout.write_all(render_event(event).as_bytes())?;
        } else {
            let mut rendered = render_event(event);
            rendered.push('\n');
            stdout.write_all(rendered.as_bytes())?;
        }
    }
    Ok(())
}

fn write_error(error: &ParseError) {
    let kind = format!("{:?}", error.kind);
    let mut message = String::new();
    write_json_string(&mut message, &error.message);
    eprintln!(
        "{{\"ok\":false,\"error\":{{\"kind\":\"{kind}\",\"offset\":{},\"message\":{message}}}}}",
        error.offset
    );
}

fn print_help() {
    eprintln!(
        "usage: toml-stream parse [--chunk-size N] [--json] [PATH]\n\
         \n\
         Parse a TOML document from PATH or stdin and write one JSON event per line.\n\
         --chunk-size N  Feed at most N bytes per read (default: 65536).\n\
         --json          Write one JSON array instead of JSON Lines."
    );
}

fn render_event(event: &Event) -> String {
    let mut output = String::new();
    output.push_str("{\"start\":");
    output.push_str(&event.start.to_string());
    output.push_str(",\"end\":");
    output.push_str(&event.end.to_string());
    output.push_str(",\"path\":");
    render_path(&event.path.0, &mut output);
    output.push_str(",\"value\":");
    render_value(&event.value, &mut output);
    output.push('}');
    output
}

fn render_path(segments: &[PathSegment], output: &mut String) {
    output.push('[');
    for (index, segment) in segments.iter().enumerate() {
        if index > 0 {
            output.push(',');
        }
        match segment {
            PathSegment::Key(key) => {
                output.push_str("{\"key\":");
                write_json_string(output, key);
                output.push('}');
            }
            PathSegment::Index(value) => {
                output.push_str("{\"index\":");
                output.push_str(&value.to_string());
                output.push('}');
            }
        }
    }
    output.push(']');
}

fn render_value(value: &Value, output: &mut String) {
    match value {
        Value::String(text) => {
            output.push_str("{\"type\":\"string\",\"value\":");
            write_json_string(output, text);
            output.push('}');
        }
        Value::Integer(number) => {
            output.push_str("{\"type\":\"integer\",\"value\":");
            output.push_str(&number.to_string());
            output.push('}');
        }
        Value::Float(number) => {
            output.push_str("{\"type\":\"float\",\"value\":");
            if number.is_finite() {
                output.push_str(&format!("{number}"));
            } else {
                output.push_str("null");
            }
            output.push_str(",\"finite\":");
            output.push_str(&number.is_finite().to_string());
            output.push('}');
        }
        Value::Boolean(boolean) => {
            output.push_str("{\"type\":\"boolean\",\"value\":");
            output.push_str(&boolean.to_string());
            output.push('}');
        }
        Value::DateTime(date_time) => {
            output.push_str("{\"type\":\"");
            output.push_str(datetime_type_name(date_time.kind));
            output.push_str("\",\"kind\":\"");
            output.push_str(format!("{:?}", date_time.kind).as_str());
            output.push_str("\",\"raw\":");
            write_json_string(output, &date_time.raw);
            output.push('}');
        }
        Value::Array(values) => {
            output.push_str("{\"type\":\"array\",\"value\":[");
            for (index, value) in values.iter().enumerate() {
                if index > 0 {
                    output.push(',');
                }
                render_value(value, output);
            }
            output.push_str("]}");
        }
        Value::Table(entries) => {
            output.push_str("{\"type\":\"table\",\"entries\":[");
            for (index, (key, value)) in entries.iter().enumerate() {
                if index > 0 {
                    output.push(',');
                }
                output.push('[');
                write_json_string(output, key);
                output.push(',');
                render_value(value, output);
                output.push(']');
            }
            output.push_str("]}");
        }
    }
}

fn datetime_type_name(kind: toml_stream::DateTimeKind) -> &'static str {
    match kind {
        toml_stream::DateTimeKind::OffsetDateTime => "offset-date-time",
        toml_stream::DateTimeKind::LocalDateTime => "local-date-time",
        toml_stream::DateTimeKind::LocalDate => "local-date",
        toml_stream::DateTimeKind::LocalTime => "local-time",
    }
}

fn write_json_string(output: &mut String, text: &str) {
    output.push('"');
    for character in text.chars() {
        match character {
            '"' => output.push_str("\\\""),
            '\\' => output.push_str("\\\\"),
            '\u{08}' => output.push_str("\\b"),
            '\u{0c}' => output.push_str("\\f"),
            '\n' => output.push_str("\\n"),
            '\r' => output.push_str("\\r"),
            '\t' => output.push_str("\\t"),
            control if control <= '\u{1f}' || control == '\u{7f}' => {
                output.push_str(&format!("\\u{:04x}", control as u32));
            }
            other => output.push(other),
        }
    }
    output.push('"');
}
