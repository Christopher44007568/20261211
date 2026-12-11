use toml_stream::{ErrorKind, ParseError, PathSegment, StreamParser, Value};

fn parse(input: &[u8]) -> Vec<toml_stream::Event> {
    let mut parser = StreamParser::new();
    let mut events = parser.push(input).expect("parse");
    events.extend(parser.finish().expect("finish"));
    events
}

fn parse_chunks(input: &[u8], chunks: &[usize]) -> Vec<toml_stream::Event> {
    let mut parser = StreamParser::new();
    let mut events = Vec::new();
    let mut offset = 0;
    for size in chunks {
        if offset == input.len() {
            break;
        }
        let end = offset + size;
        let end = end.min(input.len());
        events.extend(parser.push(&input[offset..end]).expect("parse"));
        offset = end;
    }
    events.extend(parser.push(&input[offset..]).expect("parse"));
    events.extend(parser.finish().expect("finish"));
    events
}

fn parse_result(input: &[u8]) -> (Vec<toml_stream::Event>, Option<ParseError>) {
    let mut parser = StreamParser::new();
    let mut events = Vec::new();
    if let Err(error) = parser.push_into(input, &mut events) {
        return (events, Some(error));
    }
    match parser.finish_into(&mut events) {
        Ok(()) => (events, None),
        Err(error) => (events, Some(error)),
    }
}

fn parse_split_result(input: &[u8], split: usize) -> (Vec<toml_stream::Event>, Option<ParseError>) {
    let mut parser = StreamParser::new();
    let mut events = Vec::new();
    if let Err(error) = parser.push_into(&input[..split], &mut events) {
        return (events, Some(error));
    }
    match parser.push_into(&input[split..], &mut events) {
        Err(error) => (events, Some(error)),
        Ok(()) => match parser.finish_into(&mut events) {
            Ok(()) => (events, None),
            Err(error) => (events, Some(error)),
        },
    }
}

const FIXTURE: &str = r#"# leading comment
title = "TOML # is data"
enabled = true
count = 1_000
ratio = -2.5e3
inline = { x = 1, y = 2, nested.value = "ok" }
[owner]
name = "Tom"
dob = 1979-05-27T07:32:00-08:00
[owner.meta]
day = 1979-05-27
clock = 07:32:00.999
[[products]]
name = "Hammer"
price = 10.5
[products.details]
weight = 1.5
[[products]]
name = "Nail"
[[fruits]]
name = "apple"
[[fruits.variety]]
name = "red"
[[fruits]]
name = "banana"
description = """
first line
second # not a comment
"""
literal = '''
raw \ text
'''
"#;

#[test]
fn parses_supported_toml_shapes() {
    let events = parse(FIXTURE.as_bytes());
    assert!(events.iter().any(|event| {
        event.path
            == toml_stream::Path::from(vec![
                PathSegment::Key("products".into()),
                PathSegment::Index(0),
                PathSegment::Key("name".into()),
            ])
            && event.value == Value::String("Hammer".into())
    }));
    assert!(events.iter().any(|event| {
        event.path
            == toml_stream::Path::from(vec![
                PathSegment::Key("fruits".into()),
                PathSegment::Index(1),
                PathSegment::Key("name".into()),
            ])
            && event.value == Value::String("banana".into())
    }));
    assert!(events.iter().any(|event| {
        event.path == toml_stream::Path::from(vec![PathSegment::Key("inline".into())])
            && event.value
                == Value::Table(vec![
                    ("x".into(), Value::Integer(1)),
                    ("y".into(), Value::Integer(2)),
                    (
                        "nested".into(),
                        Value::Table(vec![("value".into(), Value::String("ok".into()))]),
                    ),
                ])
    }));
    assert!(events.iter().any(|event| {
        event.value.type_name() == "offset-date-time"
            && event.end as usize
                == FIXTURE.find("1979-05-27T07:32:00-08:00").unwrap()
                    + "1979-05-27T07:32:00-08:00".len()
    }));
}

#[test]
fn every_single_split_matches_whole_input() {
    let whole = parse(FIXTURE.as_bytes());
    let bytes = FIXTURE.as_bytes();
    for split in 0..=bytes.len() {
        let events = parse_chunks(bytes, &[split]);
        assert_eq!(events, whole, "split at byte {split}");
    }
}

#[test]
fn fixed_and_irregular_chunks_match_whole_input() {
    let whole = parse(FIXTURE.as_bytes());
    let bytes = FIXTURE.as_bytes();
    for size in 1..=17 {
        let chunks = vec![size; bytes.len().div_ceil(size)];
        assert_eq!(
            parse_chunks(bytes, &chunks),
            whole,
            "fixed chunk size {size}"
        );
    }
    assert_eq!(parse_chunks(bytes, &[1, 2, 3, 5, 8, 13, 21, 34]), whole);
}

#[test]
fn comments_never_enter_the_grammar() {
    let input = br##"# [fake] "quote" [[also_fake]]
value = "# data, not a comment"
"key#tag" = "quoted key"
array = [
  1, # ] } " ignored
  2,
]
text = """
# not a comment
"""
"##;
    let events = parse(input);
    assert_eq!(events.len(), 4);
    assert_eq!(
        events[0].value,
        Value::String("# data, not a comment".into())
    );
    assert_eq!(events[1].path.0[0], PathSegment::Key("key#tag".into()));
    assert_eq!(
        events[2].value,
        Value::Array(vec![Value::Integer(1), Value::Integer(2)])
    );
    assert_eq!(events[3].value, Value::String("# not a comment\n".into()));
    for split in 0..=input.len() {
        assert_eq!(
            parse_split_result(input, split),
            (events.clone(), None),
            "split at byte {split}"
        );
    }
}

#[test]
fn empty_strings_and_quoted_keys_survive_quote_probe_boundaries() {
    let input = b"empty = \"\"\nliteral = ''\n\"\" = \"value\"\n";
    let events = parse(input);
    assert_eq!(events.len(), 3);
    assert_eq!(events[0].value, Value::String(String::new()));
    assert_eq!(events[1].value, Value::String(String::new()));
    assert_eq!(events[2].path.0[0], PathSegment::Key("".into()));
    for split in 0..=input.len() {
        assert_eq!(
            parse_split_result(input, split),
            (events.clone(), None),
            "split at byte {split}"
        );
    }
}

#[test]
fn temporal_types_and_offsets_are_distinct() {
    use toml_stream::DateTimeKind;

    let input = b"zulu = 1979-05-27T07:32:00Z\n\
                  offset = 1979-05-27 07:32:00+07:00\n\
                  local_dt = 1979-05-27T07:32:00.123\n\
                  date = 1979-05-27\n\
                  time = 07:32:00.5\n";
    let events = parse(input);
    let kinds: Vec<_> = events
        .iter()
        .map(|event| match &event.value {
            Value::DateTime(value) => value.kind,
            other => panic!("expected date-time, got {other:?}"),
        })
        .collect();
    assert_eq!(
        kinds,
        vec![
            DateTimeKind::OffsetDateTime,
            DateTimeKind::OffsetDateTime,
            DateTimeKind::LocalDateTime,
            DateTimeKind::LocalDate,
            DateTimeKind::LocalTime,
        ]
    );
    for split in 0..=input.len() {
        assert_eq!(
            parse_split_result(input, split),
            (events.clone(), None),
            "split at byte {split}"
        );
    }
}

#[test]
fn multiline_line_continuation_allows_trailing_whitespace() {
    let input = b"text = \"\"\"\na \\   \n   b\n\"\"\"\n";
    let events = parse(input);
    assert_eq!(events[0].value, Value::String("a b\n".into()));
    for split in 0..=input.len() {
        assert_eq!(
            parse_split_result(input, split),
            (events.clone(), None),
            "split at byte {split}"
        );
    }
}

#[test]
fn integer_bounds_are_checked_at_the_value_offset() {
    let input = b"min = -9223372036854775808\nmax = 9223372036854775807\n";
    let events = parse(input);
    assert_eq!(events[0].value, Value::Integer(i64::MIN));
    assert_eq!(events[1].value, Value::Integer(i64::MAX));

    let invalid = b"value = 9223372036854775808\n";
    let (_, error) = parse_result(invalid);
    let error = error.expect("out-of-range integer must fail");
    assert_eq!(error.kind, ErrorKind::InvalidValue);
    assert_eq!(error.offset, 8);
}

#[test]
fn array_tables_share_exactly_one_namespace() {
    let input = r#"[[route]]
name = "a"
[[route]]
name = "b"
[[route.hop]]
host = "x"
[[route.hop]]
host = "y"
"#;
    let input = input.as_bytes();
    let events = parse(input);
    let names: Vec<_> = events
        .iter()
        .filter(|event| event.path.0.last() == Some(&PathSegment::Key("name".into())))
        .map(|event| event.value.clone())
        .collect();
    assert_eq!(
        names,
        vec![Value::String("a".into()), Value::String("b".into())]
    );
    let hosts: Vec<_> = events
        .iter()
        .filter(|event| event.path.0.last() == Some(&PathSegment::Key("host".into())))
        .collect();
    assert_eq!(
        hosts[0].path.0[0..2],
        [PathSegment::Key("route".into()), PathSegment::Index(1),]
    );
    assert_eq!(
        hosts[1].path.0[0..2],
        [PathSegment::Key("route".into()), PathSegment::Index(1),]
    );
    assert_eq!(
        hosts[0].path.0[2..4],
        [PathSegment::Key("hop".into()), PathSegment::Index(0),]
    );
    assert_eq!(
        hosts[1].path.0[2..4],
        [PathSegment::Key("hop".into()), PathSegment::Index(1),]
    );
}

#[test]
fn document_reset_restarts_array_table_indices() {
    let mut parser = StreamParser::new();
    let mut first = parser.push(b"[[entry]]\nvalue = 1\n").unwrap();
    first.extend(parser.finish().unwrap());
    assert_eq!(
        first[0].path,
        toml_stream::Path::from(vec![
            PathSegment::Key("entry".into()),
            PathSegment::Index(0),
            PathSegment::Key("value".into()),
        ])
    );

    let mut second = parser.push(b"[[entry]]\nvalue = 2\n").unwrap();
    second.extend(parser.finish().unwrap());
    assert_eq!(second[0].path, first[0].path);
}

#[test]
fn duplicate_conflicts_are_chunk_invariant() {
    let cases: &[(&[u8], ErrorKind, usize)] = &[
        (b"a = 1\na = 2\n", ErrorKind::DuplicateKey, 6),
        (b"a.b = 1\na.b = 2\n", ErrorKind::DuplicateKey, 10),
        (b"a = { x = 1, x = 2 }\n", ErrorKind::DuplicateKey, 13),
        (b"[a]\nx = 1\n[a]\ny = 2\n", ErrorKind::TableConflict, 11),
        (b"a = 1\n[a]\nx = 2\n", ErrorKind::TableConflict, 7),
        (b"[[a]]\nx = 1\n[a]\ny = 2\n", ErrorKind::TableConflict, 13),
    ];
    for (input, kind, offset) in cases {
        let (events, error) = parse_result(input);
        let error = error.expect("input must fail");
        assert_eq!(error.kind, *kind);
        assert_eq!(error.offset, *offset as u64);
        for split in 0..=input.len() {
            let (split_events, split_error) = parse_split_result(input, split);
            assert_eq!(split_events, events, "events at split {split}");
            assert_eq!(split_error, Some(error.clone()), "error at split {split}");
        }
    }
}

#[test]
fn same_value_different_path_still_conflicts() {
    let input = b"a.b = 42\na.b = 42\n";
    let (_, error) = parse_result(input);
    let error = error.expect("duplicate path must fail even with equal values");
    assert_eq!(error.kind, ErrorKind::DuplicateKey);
    assert_eq!(error.offset, 11);
}

#[test]
fn inline_tables_allow_dotted_implicit_tables_but_not_redefinition() {
    let valid = parse(b"value = { a.b = 1, a.c = 2 }\n");
    assert_eq!(
        valid[0].value,
        Value::Table(vec![(
            "a".into(),
            Value::Table(vec![
                ("b".into(), Value::Integer(1)),
                ("c".into(), Value::Integer(2)),
            ]),
        )])
    );

    let invalid = b"value = { a = { b = 1 }, a.c = 2 }\n";
    let (_, error) = parse_result(invalid);
    let error = error.expect("explicit inline table must not be extended");
    assert_eq!(error.kind, ErrorKind::DuplicateKey);
    for split in 0..=invalid.len() {
        assert_eq!(
            parse_split_result(invalid, split),
            (Vec::new(), Some(error.clone())),
            "split at byte {split}"
        );
    }
}

#[test]
fn nesting_limit_fails_with_stable_offset() {
    let input = format!("value = {}{}\n", "[".repeat(140), "]".repeat(140));
    let input = input.as_bytes();
    let (events, error) = parse_result(input);
    assert!(events.is_empty());
    let error = error.expect("nesting limit must fail");
    assert_eq!(error.kind, ErrorKind::LimitExceeded);
    for split in 0..=input.len() {
        let (split_events, split_error) = parse_split_result(input, split);
        assert_eq!(split_events, events, "events at split {split}");
        assert_eq!(split_error, Some(error.clone()), "error at split {split}");
    }
}

#[test]
fn framing_state_stays_below_64_kib() {
    let mut parser = StreamParser::new();
    let mut input = b"long = \"".to_vec();
    input.extend(std::iter::repeat_n(b'x', 40_000));
    parser.push(&input).unwrap();
    assert!(parser.retained_bytes() < 64 * 1024);
    assert!(parser.framing_capacity_bytes() < 64 * 1024);
    parser.reset();
}

#[test]
fn oversized_unfinished_statement_fails_before_buffering_more() {
    let mut input = b"value = [".to_vec();
    input.extend(std::iter::repeat_n(b'1', 50_000));
    let (_, error) = parse_result(&input);
    let error = error.expect("oversized statement must fail");
    assert_eq!(error.kind, ErrorKind::LimitExceeded);
    assert_eq!(error.offset, toml_stream::MAX_PENDING_BYTES as u64);
}

#[test]
fn prefixed_integers_with_letter_e_are_not_floats() {
    let input = b"hex = 0xDEAD_BEEF\nexponent = 1E2\n";
    let events = parse(input);
    assert_eq!(events.len(), 2);
    assert_eq!(events[0].value, Value::Integer(0xDEAD_BEEF_u64 as i64));
    assert_eq!(events[1].value, Value::Float(100.0));
    for split in 0..=input.len() {
        assert_eq!(
            parse_chunks(input, &[split]),
            events,
            "split at byte {split}"
        );
    }
}

#[test]
fn escaped_quotes_survive_every_split() {
    let inputs: &[&[u8]] = &[
        br#"a = "x\"y""#,
        br#"a = "backslashes: \\""#,
        b"arr = [\"a\\\"b\", 2]\n",
    ];
    for input in inputs {
        let whole = parse(input);
        assert_eq!(whole.len(), 1, "input should produce one event: {input:?}");
        for split in 0..=input.len() {
            assert_eq!(
                parse_chunks(input, &[split]),
                whole,
                "escaped-quote input split at byte {split}: {input:?}"
            );
        }
    }
}

#[test]
fn contract_fixture_passes_every_single_split() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join("contract.toml");
    let input = std::fs::read(path).expect("contract fixture exists");
    let whole = parse(&input);
    assert_eq!(whole.len(), 52);
    for split in 0..=input.len() {
        assert_eq!(
            parse_chunks(&input, &[split]),
            whole,
            "contract fixture split at byte {split}"
        );
    }
}

#[test]
fn repeated_array_tables_keep_stable_indices() {
    let mut input = String::new();
    for index in 0..2_000usize {
        input.push_str("[[items]]\n");
        input.push_str(&format!("id = {index}\n"));
        input.push_str(&format!("name = \"item-{index}\"\n"));
    }
    let events = parse(input.as_bytes());
    let last_id = events
        .iter()
        .rev()
        .find(|event| event.path.0.last() == Some(&PathSegment::Key("id".into())))
        .expect("last id event exists");
    assert_eq!(
        last_id.path,
        toml_stream::Path::from(vec![
            PathSegment::Key("items".into()),
            PathSegment::Index(1_999),
            PathSegment::Key("id".into()),
        ])
    );
    assert_eq!(last_id.value, Value::Integer(1_999));
}

#[test]
fn repeated_array_workload_state_stays_below_64_kib() {
    let mut input = String::new();
    for index in 0..20_000usize {
        input.push_str("[[items]]\n");
        input.push_str(&format!("id = {index}\n"));
        input.push_str(&format!("name = \"item-{index}\"\n"));
    }

    let mut parser = StreamParser::new();
    let mut events = Vec::new();
    parser
        .push_into(input.as_bytes(), &mut events)
        .expect("large repeated array workload is valid");

    let state_bytes = parser.state_bytes();
    assert!(
        state_bytes < 64 * 1024,
        "parser state high-water approximation was {state_bytes} bytes"
    );

    parser
        .finish_into(&mut events)
        .expect("finish repeated array workload");
    assert_eq!(events.len(), 40_000);
}
