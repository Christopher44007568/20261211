use std::env;
use std::fs;
use std::process::ExitCode;
use std::time::Instant;

use toml_stream::StreamParser;

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut target_bytes = 100 * 1024 * 1024usize;
    let mut mode = "records".to_owned();
    let mut rounds = 5usize;
    let mut chunk_size = 64 * 1024usize;
    let mut report_path = None;
    let mut gate_mbps = 120.0f64;
    let mut check_gate = false;

    let mut index = 0;
    while index < args.len() {
        let arg = &args[index];
        match arg.as_str() {
            "--bytes" => {
                index += 1;
                target_bytes = parse_size(&args[index]);
            }
            "--mode" => {
                index += 1;
                mode = args[index].clone();
            }
            "--rounds" => {
                index += 1;
                rounds = args[index].parse().expect("invalid --rounds");
            }
            "--chunk-size" => {
                index += 1;
                chunk_size = args[index].parse().expect("invalid --chunk-size");
            }
            "--report" => {
                index += 1;
                report_path = Some(args[index].clone());
            }
            "--gate" => {
                index += 1;
                gate_mbps = args[index].parse().expect("invalid --gate");
                check_gate = true;
            }
            "--check" => check_gate = true,
            "--help" | "-h" => {
                println!(
                    "usage: toml-stream-bench [BYTES] [records|scalars|comments|rich] [options]"
                );
                return ExitCode::SUCCESS;
            }
            value if value.parse::<usize>().is_ok() => {
                target_bytes = value.parse().expect("numeric argument");
            }
            value if matches!(value, "records" | "scalars" | "comments" | "rich") => {
                mode = value.to_owned();
            }
            other => {
                eprintln!("unknown argument: {other}");
                return ExitCode::from(64);
            }
        }
        index += 1;
    }

    let input = workload(target_bytes, &mode);
    let mut measurements = Vec::with_capacity(rounds);
    let mut event_counts = Vec::with_capacity(rounds);
    let mut framing_capacity = 0usize;
    let mut parser_state_bytes = 0usize;

    for _ in 0..rounds {
        let started = Instant::now();
        let mut parser = StreamParser::new();
        let mut count = 0usize;
        for chunk in input.chunks(chunk_size) {
            count += parser.push(chunk).expect("benchmark input is valid").len();
        }
        parser_state_bytes = parser.state_bytes();
        count += parser.finish().expect("benchmark input is valid").len();
        let elapsed = started.elapsed().as_secs_f64();
        framing_capacity = parser.framing_capacity_bytes();
        measurements.push(elapsed);
        event_counts.push(count);

        let mib_per_second = input.len() as f64 / (1024.0 * 1024.0) / elapsed;
        let mb_per_second = input.len() as f64 / 1_000_000.0 / elapsed;
        println!(
            "{:.1} MiB, {} events, {:.1} MiB/s ({:.1} MB/s), {:.3}s",
            input.len() as f64 / (1024.0 * 1024.0),
            count,
            mib_per_second,
            mb_per_second,
            elapsed
        );
    }

    let mut speeds_mb: Vec<f64> = measurements
        .iter()
        .map(|elapsed| input.len() as f64 / 1_000_000.0 / elapsed)
        .collect();
    let mut speeds_mib: Vec<f64> = measurements
        .iter()
        .map(|elapsed| input.len() as f64 / (1024.0 * 1024.0) / elapsed)
        .collect();
    speeds_mb.sort_by(|a, b| a.partial_cmp(b).unwrap());
    speeds_mib.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let median_index = (rounds - 1) / 2;
    let best_mb = *speeds_mb.iter().next_back().unwrap();
    let median_mb = speeds_mb[median_index];
    let best_mib = *speeds_mib.iter().next_back().unwrap();
    let median_mib = speeds_mib[median_index];
    let gate_passed = best_mb >= gate_mbps;
    let rss_kib = process_rss_kib();

    let report = serde_like_json(&BenchReport {
        status: if gate_passed || !check_gate {
            "pass"
        } else {
            "fail"
        },
        target_bytes: input.len(),
        mode: &mode,
        chunk_size,
        rounds,
        event_counts,
        elapsed_seconds: measurements,
        throughput_mb_per_s: speeds_mb,
        throughput_mib_per_s: speeds_mib,
        best_mb_per_s: best_mb,
        median_mb_per_s: median_mb,
        best_mib_per_s: best_mib,
        median_mib_per_s: median_mib,
        gate_mb_per_s: gate_mbps,
        gate_passed,
        parser_framing_capacity_bytes: framing_capacity,
        parser_state_bytes,
        process_rss_kib: rss_kib,
    });

    if let Some(path) = &report_path {
        fs::write(path, format!("{report}\n")).expect("write benchmark report");
        println!("report: {path}");
    }
    println!(
        "median {median_mb:.1} MB/s ({median_mib:.1} MiB/s), best {best_mb:.1} MB/s ({best_mib:.1} MiB/s); gate {gate_mbps} MB/s: {}",
        if gate_passed { "PASS" } else { "FAIL" }
    );

    if check_gate && !gate_passed {
        ExitCode::from(1)
    } else {
        ExitCode::SUCCESS
    }
}

fn parse_size(value: &str) -> usize {
    let value = value.trim();
    if let Some(number) = value.strip_suffix("MiB") {
        number.parse::<usize>().unwrap() * 1024 * 1024
    } else if let Some(number) = value.strip_suffix("MB") {
        number.parse::<usize>().unwrap() * 1_000_000
    } else if let Some(number) = value.strip_suffix("KiB") {
        number.parse::<usize>().unwrap() * 1024
    } else if let Some(number) = value.strip_suffix("KB") {
        number.parse::<usize>().unwrap() * 1000
    } else {
        value.parse().expect("invalid byte size")
    }
}

fn workload(target: usize, mode: &str) -> Vec<u8> {
    let mut output = Vec::with_capacity(target + 256);
    let mut index = 0usize;
    while output.len() < target {
        let record = match mode {
            "comments" => format!("# comment {index} [not syntax] # still a comment\n"),
            "scalars" => format!("value_{index} = {index}\n"),
            "rich" => format!(
                "[[items]]\nid = {index}\nname = \"item-{index}\"\nenabled = true\nratio = 1.25\n\
                 when = 2024-01-02T03:04:05+08:00\ninline = {{ a = 1, b = \"x-{index}\" }}\n\
                 note = \"\"\"\nmulti {index} # not comment\nline\n\"\"\"\n"
            ),
            _ => format!(
                "[[items]]\nid = {index}\nname = \"item-{index}\"\n\
                 enabled = true\nratio = 1.25\nwhen = 2024-01-02T03:04:05+08:00\n"
            ),
        };
        output.extend_from_slice(record.as_bytes());
        index += 1;
    }
    output
}

fn process_rss_kib() -> Option<u64> {
    let status = fs::read_to_string("/proc/self/status").ok()?;
    for line in status.lines() {
        if let Some(value) = line.strip_prefix("VmRSS:") {
            let number = value.split_whitespace().next()?;
            return number.parse().ok();
        }
    }
    None
}

struct BenchReport<'a> {
    status: &'a str,
    target_bytes: usize,
    mode: &'a str,
    chunk_size: usize,
    rounds: usize,
    event_counts: Vec<usize>,
    elapsed_seconds: Vec<f64>,
    throughput_mb_per_s: Vec<f64>,
    throughput_mib_per_s: Vec<f64>,
    best_mb_per_s: f64,
    median_mb_per_s: f64,
    best_mib_per_s: f64,
    median_mib_per_s: f64,
    gate_mb_per_s: f64,
    gate_passed: bool,
    parser_framing_capacity_bytes: usize,
    parser_state_bytes: usize,
    process_rss_kib: Option<u64>,
}

fn serde_like_json(report: &BenchReport<'_>) -> String {
    let mut output = String::new();
    output.push_str("{\n");
    json_string_field(&mut output, "status", report.status, true);
    output.push_str(&format!("  \"target_bytes\": {},\n", report.target_bytes));
    json_string_field(&mut output, "mode", report.mode, true);
    output.push_str(&format!("  \"chunk_size\": {},\n", report.chunk_size));
    output.push_str(&format!("  \"rounds\": {},\n", report.rounds));
    output.push_str("  \"event_counts\": [");
    output.push_str(
        &report
            .event_counts
            .iter()
            .map(|value| value.to_string())
            .collect::<Vec<_>>()
            .join(", "),
    );
    output.push_str("],\n");
    write_f64_array(&mut output, "elapsed_seconds", &report.elapsed_seconds);
    write_f64_array(
        &mut output,
        "throughput_mb_per_s",
        &report.throughput_mb_per_s,
    );
    write_f64_array(
        &mut output,
        "throughput_mib_per_s",
        &report.throughput_mib_per_s,
    );
    output.push_str(&format!(
        "  \"best_mb_per_s\": {:.3},\n",
        report.best_mb_per_s
    ));
    output.push_str(&format!(
        "  \"median_mb_per_s\": {:.3},\n",
        report.median_mb_per_s
    ));
    output.push_str(&format!(
        "  \"best_mib_per_s\": {:.3},\n",
        report.best_mib_per_s
    ));
    output.push_str(&format!(
        "  \"median_mib_per_s\": {:.3},\n",
        report.median_mib_per_s
    ));
    output.push_str(&format!("  \"gate_mb_per_s\": {},\n", report.gate_mb_per_s));
    output.push_str(&format!("  \"gate_passed\": {},\n", report.gate_passed));
    output.push_str(&format!(
        "  \"parser_framing_capacity_bytes\": {},\n",
        report.parser_framing_capacity_bytes
    ));
    output.push_str(&format!(
        "  \"parser_state_bytes\": {},\n",
        report.parser_state_bytes
    ));
    match report.process_rss_kib {
        Some(rss) => output.push_str(&format!("  \"process_rss_kib\": {rss}\n")),
        None => output.push_str("  \"process_rss_kib\": null\n"),
    }
    output.push('}');
    output
}

fn json_string_field(output: &mut String, name: &str, value: &str, comma: bool) {
    output.push_str(&format!("  \"{name}\": \""));
    for character in value.chars() {
        match character {
            '"' => output.push_str("\\\""),
            '\\' => output.push_str("\\\\"),
            other => output.push(other),
        }
    }
    output.push_str("\",");
    if comma {
        output.push('\n');
    }
}

fn write_f64_array(output: &mut String, name: &str, values: &[f64]) {
    output.push_str(&format!("  \"{name}\": ["));
    for (index, value) in values.iter().enumerate() {
        if index > 0 {
            output.push_str(", ");
        }
        output.push_str(&format!("{value:.6}"));
    }
    output.push_str("],\n");
}
