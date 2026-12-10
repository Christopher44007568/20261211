use crate::json_min::{parse as parse_json, JsonValue};
use std::fs;
use std::io::{Read, Write};
use std::time::Instant;
use tail_dependence::{Focus, TailBudget, TailEstimator};

const GATE_RPS: f64 = 1_000_000.0;

struct Options {
    command: String,
    inputs: Vec<String>,
    format: Option<String>,
    output: Option<String>,
    probability: Option<f64>,
    count: Option<usize>,
    confidence: f64,
    focus: Focus,
    records: u64,
    rounds: u32,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            command: "estimate".into(),
            inputs: Vec::new(),
            format: None,
            output: None,
            probability: None,
            count: None,
            confidence: 0.95,
            focus: Focus::Auto,
            records: 1_000_000,
            rounds: 3,
        }
    }
}

pub fn run(argv: Vec<String>) -> i32 {
    match execute(argv) {
        Ok(()) => 0,
        Err(error) => {
            eprintln!("tail-dependence: {error}");
            2
        }
    }
}

fn execute(argv: Vec<String>) -> Result<(), String> {
    if argv.iter().any(|arg| arg == "--help" || arg == "-h") {
        print_help();
        return Ok(());
    }

    let mut options = Options::default();
    let mut index = 0_usize;
    if argv
        .first()
        .is_some_and(|first| first == "estimate" || first == "bench")
    {
        options.command = argv[0].clone();
        index = 1;
    }

    while index < argv.len() {
        let argument = &argv[index];
        let (key, inline_value) = match argument.split_once('=') {
            Some((key, value)) => (key.to_string(), Some(value.to_string())),
            None => (argument.clone(), None),
        };

        let takes_value = matches!(
            key.as_str(),
            "--input"
                | "--input-file"
                | "--format"
                | "--output"
                | "--tail-probability"
                | "--tail-count"
                | "--confidence"
                | "--focus"
                | "--records"
                | "--rounds"
        );
        let value = match inline_value {
            Some(value) => Some(value),
            None if takes_value => {
                index += 1;
                Some(
                    argv.get(index)
                        .cloned()
                        .ok_or_else(|| format!("missing value for {key}"))?,
                )
            }
            None => None,
        };

        match key.as_str() {
            "--input" | "--input-file" => options.inputs.push(required_value(&key, value)?),
            "--format" => options.format = Some(required_value(&key, value)?),
            "--output" => options.output = Some(required_value(&key, value)?),
            "--tail-probability" => {
                options.probability = Some(parse_number(&key, &required_value(&key, value)?)?)
            }
            "--tail-count" => {
                options.count = Some(
                    required_value(&key, value)?
                        .parse::<usize>()
                        .map_err(|_| format!("{key} must be a positive integer"))?,
                )
            }
            "--confidence" => {
                options.confidence = parse_number(&key, &required_value(&key, value)?)?;
            }
            "--focus" => {
                options.focus = Focus::parse(&required_value(&key, value)?)?;
            }
            "--records" => {
                options.records = required_value(&key, value)?
                    .parse::<u64>()
                    .map_err(|_| format!("{key} must be a positive integer"))?;
            }
            "--rounds" => {
                options.rounds = required_value(&key, value)?
                    .parse::<u32>()
                    .map_err(|_| format!("{key} must be a positive integer"))?;
            }
            other if !other.starts_with('-') => options.inputs.push(other.to_string()),
            other => return Err(format!("unknown option: {other}")),
        }

        index += 1;
    }

    if options.command == "bench" {
        return run_bench(&options);
    }

    run_estimate(&options)
}

fn required_value(key: &str, value: Option<String>) -> Result<String, String> {
    value.ok_or_else(|| format!("missing value for {key}"))
}

fn parse_number(key: &str, text: &str) -> Result<f64, String> {
    text.parse::<f64>()
        .map_err(|_| format!("{key} must be numeric, got {text:?}"))
}

#[derive(Debug)]
struct SourceInput {
    name: String,
    text: String,
    format: String,
}

fn run_estimate(options: &Options) -> Result<(), String> {
    if options.count.is_some() && options.probability.is_some() {
        return Err("--tail-count and --tail-probability are mutually exclusive".into());
    }

    let mut sources = Vec::new();
    if options.inputs.is_empty() {
        let mut text = String::new();
        std::io::stdin()
            .read_to_string(&mut text)
            .map_err(|error| format!("read stdin: {error}"))?;
        let format = options
            .format
            .clone()
            .unwrap_or_else(|| detect_format("<stdin>", &text));
        sources.push(SourceInput {
            name: "<stdin>".into(),
            text,
            format,
        });
    } else {
        for path in &options.inputs {
            let text = if path == "-" {
                let mut buffer = String::new();
                std::io::stdin()
                    .read_to_string(&mut buffer)
                    .map_err(|error| format!("read stdin: {error}"))?;
                buffer
            } else {
                fs::read_to_string(path).map_err(|error| format!("read {path}: {error}"))?
            };
            let format = options
                .format
                .clone()
                .unwrap_or_else(|| detect_format(path, &text));
            sources.push(SourceInput {
                name: path.clone(),
                text,
                format,
            });
        }
    }

    let budget = if let Some(count) = options.count {
        TailBudget::count(count)?
    } else {
        let probability = options.probability.unwrap_or(0.05);
        let complete_n = sources
            .iter()
            .map(|source| count_complete_pairs(&source.text, &source.format, &source.name))
            .collect::<Result<Vec<_>, _>>()?
            .into_iter()
            .sum::<usize>() as u64;
        TailBudget::probability(probability, complete_n)?
    };

    let mut estimator = TailEstimator::new(budget, options.confidence)?.with_focus(options.focus);
    for source in &sources {
        process_text(&source.text, &source.format, &source.name, &mut estimator)?;
    }

    let report = estimator.report();
    let json = report.to_json();
    if let Some(output) = &options.output {
        fs::write(output, &json).map_err(|error| format!("write {output}: {error}"))?;
    } else {
        println!("{json}");
    }
    Ok(())
}

fn detect_format(path: &str, text: &str) -> String {
    let lower = path.to_ascii_lowercase();
    if lower.ends_with(".jsonl") || lower.ends_with(".ndjson") {
        return "jsonl".into();
    }
    if lower.ends_with(".json") {
        return "json".into();
    }
    if lower.ends_with(".tsv") {
        return "tsv".into();
    }
    if lower.ends_with(".csv") {
        return "csv".into();
    }
    let trimmed = text.trim_start();
    if trimmed.starts_with('{') || trimmed.starts_with('[') {
        "jsonl".into()
    } else {
        "csv".into()
    }
}

fn process_text(
    text: &str,
    format: &str,
    source: &str,
    estimator: &mut TailEstimator,
) -> Result<(), String> {
    match format.to_ascii_lowercase().as_str() {
        "jsonl" | "ndjson" => process_jsonl(text, source, estimator),
        "json" => process_json_document(text, source, estimator),
        "csv" | "tsv" => process_csv(text, format, source, estimator),
        other => Err(format!(
            "unsupported format {other:?}; use jsonl, json, csv, or tsv"
        )),
    }
}

fn process_jsonl(text: &str, source: &str, estimator: &mut TailEstimator) -> Result<(), String> {
    for (line_number, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let value = parse_json(line)
            .map_err(|error| format!("{source}:{}: JSON error: {error}", line_number + 1))?;
        process_json_record(&value, estimator)
            .map_err(|error| format!("{source}:{}: {error}", line_number + 1))?;
    }
    Ok(())
}

fn process_json_document(
    text: &str,
    source: &str,
    estimator: &mut TailEstimator,
) -> Result<(), String> {
    let value = parse_json(text).map_err(|error| format!("{source}: JSON error: {error}"))?;
    match value {
        JsonValue::Array(records) => {
            for (index, record) in records.iter().enumerate() {
                process_json_record(record, estimator)
                    .map_err(|error| format!("{source}: record {index}: {error}"))?;
            }
        }
        record => {
            process_json_record(&record, estimator).map_err(|error| format!("{source}: {error}"))?
        }
    }
    Ok(())
}

fn process_json_record(record: &JsonValue, estimator: &mut TailEstimator) -> Result<(), String> {
    let (x, y) = extract_json_pair(record);
    estimator.add_record(x, y);
    Ok(())
}

fn extract_json_pair(record: &JsonValue) -> (Option<f64>, Option<f64>) {
    if let Some(array) = record.as_array() {
        let x = array.first().and_then(JsonValue::as_f64);
        let y = array.get(1).and_then(JsonValue::as_f64);
        return (x, y);
    }

    let x = record
        .get("x")
        .or_else(|| record.get("X"))
        .or_else(|| record.get("x_value"))
        .or_else(|| record.get("value_x"))
        .or_else(|| record.get("rank_x"))
        .and_then(JsonValue::as_f64);
    let y = record
        .get("y")
        .or_else(|| record.get("Y"))
        .or_else(|| record.get("y_value"))
        .or_else(|| record.get("value_y"))
        .or_else(|| record.get("rank_y"))
        .and_then(JsonValue::as_f64);
    (x, y)
}

fn count_complete_pairs(text: &str, format: &str, source: &str) -> Result<usize, String> {
    match format.to_ascii_lowercase().as_str() {
        "jsonl" | "ndjson" => {
            let mut count = 0;
            for (line_number, line) in text.lines().enumerate() {
                let line = line.trim();
                if line.is_empty() {
                    continue;
                }
                let value = parse_json(line).map_err(|error| {
                    format!("{source}:{}: JSON error: {error}", line_number + 1)
                })?;
                let (x, y) = extract_json_pair(&value);
                if x.is_some() && y.is_some() {
                    count += 1;
                }
            }
            Ok(count)
        }
        "json" => {
            let value =
                parse_json(text).map_err(|error| format!("{source}: JSON error: {error}"))?;
            let records: Vec<&JsonValue> = match &value {
                JsonValue::Array(records) => records.iter().collect(),
                record => vec![record],
            };
            Ok(records
                .iter()
                .filter(|record| {
                    let (x, y) = extract_json_pair(record);
                    x.is_some() && y.is_some()
                })
                .count())
        }
        "csv" | "tsv" => count_csv_complete_pairs(text, format, source),
        other => Err(format!("unsupported format {other:?}")),
    }
}

fn count_csv_complete_pairs(text: &str, format: &str, source: &str) -> Result<usize, String> {
    let delimiter = csv_delimiter(text, format);
    let mut lines = text.lines().map(str::trim).filter(|line| !line.is_empty());
    let first = lines
        .next()
        .ok_or_else(|| format!("{source}: empty CSV input"))?;
    let first_fields = split_csv_line(first, delimiter);
    let headers: Vec<String> = first_fields
        .iter()
        .map(|field| field.trim().to_ascii_lowercase())
        .collect();
    let (x_index, y_index, has_header) = if let (Some(x), Some(y)) = (
        find_column(&headers, &["x", "x_value", "value_x", "rank_x", "rx"]),
        find_column(&headers, &["y", "y_value", "value_y", "rank_y", "ry"]),
    ) {
        (x, y, true)
    } else {
        (0usize, 1usize, false)
    };

    let mut count = 0;
    if !has_header {
        let x = parse_optional_number(first_fields.get(x_index).map(String::as_str));
        let y = parse_optional_number(first_fields.get(y_index).map(String::as_str));
        if x.is_some() && y.is_some() {
            count += 1;
        }
    }

    for line in lines {
        let fields = split_csv_line(line, delimiter);
        let x = parse_optional_number(fields.get(x_index).map(String::as_str));
        let y = parse_optional_number(fields.get(y_index).map(String::as_str));
        if x.is_some() && y.is_some() {
            count += 1;
        }
    }
    Ok(count)
}

fn csv_delimiter(text: &str, format: &str) -> char {
    if format.eq_ignore_ascii_case("tsv") || (text.contains('\t') && !text.contains(',')) {
        '\t'
    } else if text.contains(';') && !text.contains(',') {
        ';'
    } else {
        ','
    }
}

fn process_csv(
    text: &str,
    format: &str,
    source: &str,
    estimator: &mut TailEstimator,
) -> Result<(), String> {
    let delimiter = csv_delimiter(text, format);

    let mut lines = text.lines().map(str::trim).filter(|line| !line.is_empty());
    let first = lines
        .next()
        .ok_or_else(|| format!("{source}: empty CSV input"))?;
    let first_fields = split_csv_line(first, delimiter);
    let lower_headers: Vec<String> = first_fields
        .iter()
        .map(|field| field.trim().to_ascii_lowercase())
        .collect();

    let (x_index, y_index, has_header) = if let (Some(x), Some(y)) = (
        find_column(&lower_headers, &["x", "x_value", "value_x", "rank_x", "rx"]),
        find_column(&lower_headers, &["y", "y_value", "value_y", "rank_y", "ry"]),
    ) {
        (x, y, true)
    } else {
        (0usize, 1usize, false)
    };

    if !has_header {
        let x = parse_optional_number(first_fields.get(x_index).map(String::as_str));
        let y = parse_optional_number(first_fields.get(y_index).map(String::as_str));
        estimator.add_record(x, y);
    }

    for (line_number, line) in lines.enumerate() {
        let fields = split_csv_line(line, delimiter);
        let x = parse_optional_number(fields.get(x_index).map(String::as_str));
        let y = parse_optional_number(fields.get(y_index).map(String::as_str));
        estimator.add_record(x, y);
        let _ = line_number;
    }
    Ok(())
}

fn find_column(headers: &[String], aliases: &[&str]) -> Option<usize> {
    headers
        .iter()
        .position(|header| aliases.contains(&header.as_str()))
}

fn split_csv_line(line: &str, delimiter: char) -> Vec<String> {
    let mut fields = Vec::new();
    let mut current = String::new();
    let mut quoted = false;
    let mut characters = line.chars().peekable();

    while let Some(ch) = characters.next() {
        if ch == '"' {
            if quoted && characters.peek() == Some(&'"') {
                characters.next();
                current.push('"');
            } else {
                quoted = !quoted;
            }
        } else if ch == delimiter && !quoted {
            fields.push(std::mem::take(&mut current));
        } else {
            current.push(ch);
        }
    }
    fields.push(current);
    fields
}

fn parse_optional_number(field: Option<&str>) -> Option<f64> {
    let text = field?.trim().trim_matches('"');
    if text.is_empty()
        || text.eq_ignore_ascii_case("null")
        || text.eq_ignore_ascii_case("na")
        || text.eq_ignore_ascii_case("n/a")
        || text.eq_ignore_ascii_case("nan")
    {
        return None;
    }
    text.parse::<f64>().ok()
}

fn run_bench(options: &Options) -> Result<(), String> {
    let records = options.records.max(1);
    let rounds = options.rounds.max(1);
    let budget = if let Some(count) = options.count {
        TailBudget::count(count)?
    } else {
        let probability = options.probability.unwrap_or(0.05);
        TailBudget::probability(probability, records)?
    };
    let mut round_values = Vec::with_capacity(rounds as usize);
    let mut round_json = Vec::new();

    for round in 0..rounds {
        let mut estimator = TailEstimator::new(budget, 0.95)?;
        let start = Instant::now();
        for index in 0..records {
            let x = unit_random(index.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x1234_5678_9abc_def0);
            let y = unit_random(index.wrapping_mul(0xbf58_476d_1ce4_e5b9) ^ 0x0fed_cba9_8765_4321);
            estimator.add_pair(x, y);
        }
        let elapsed = start.elapsed().as_secs_f64();
        let report = estimator.report();
        let rps = records as f64 / elapsed;
        std::hint::black_box(report.n);
        std::hint::black_box(report.joint_rank_pairs);
        round_values.push(rps);
        round_json.push(format!(
            "{{\"round\":{},\"elapsed_secs\":{:.9},\"rps\":{:.3},\"active_rank_levels\":{},\"joint_rank_pairs\":{}}}",
            round + 1,
            elapsed,
            rps,
            report.active_rank_levels,
            report.joint_rank_pairs,
        ));
    }

    round_values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let median = round_values[round_values.len() / 2];
    let pass = median >= GATE_RPS;
    println!(
        "{{\"bench\":\"tail_dependence_update\",\"records\":{},\"rounds\":[{}],\"median_rps\":{:.3},\"min_rps\":{:.3},\"gate_rps\":{},\"pass\":{}}}",
        records,
        round_json.join(","),
        median,
        round_values[0],
        GATE_RPS as u64,
        pass
    );
    if pass {
        Ok(())
    } else {
        Err(format!(
            "throughput {median:.0} records/s below gate {GATE_RPS:.0}"
        ))
    }
}

fn splitmix64(mut state: u64) -> u64 {
    state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn unit_random(seed: u64) -> f64 {
    (splitmix64(seed) >> 11) as f64 / (1_u64 << 53) as f64
}

fn print_help() {
    println!(
        r#"tail-dependence — streaming rank-based joint tail dependence estimator

USAGE:
  tail-dependence estimate [OPTIONS] [INPUT ...]
  tail-dependence bench [OPTIONS]

ESTIMATE OPTIONS:
  --input PATH              JSONL/CSV input; repeat for ordered persistent shards
  --format jsonl|json|csv|tsv
  --output PATH             Write JSON report instead of stdout
  --tail-probability Q      Tail mass in (0,1], default 0.05
  --tail-count K            Explicit number of extreme rank positions per side
  --confidence C            Binomial interval confidence, default 0.95
  --focus auto|upper|lower|cross
  -h, --help                Show this help

Input records use numeric x and y fields (or a two-element JSON array).
Null, empty CSV fields, NA and NaN are missing observations and are excluded
from joint tail events.

BENCH OPTIONS:
  --records N               Records per round, default 1,000,000
  --rounds R                Number of rounds, default 3
  --tail-probability Q      Benchmark budget, default 0.05
  --tail-count K            Use a fixed rank budget"#
    );
}

// Keep the Write trait in scope for future streaming output helpers.
#[allow(dead_code)]
fn _assert_write_trait<W: Write>(_: &W) {}
