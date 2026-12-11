use feature_drift_audit::acceptance::run as run_acceptance;
use feature_drift_audit::benchmark::run_benchmark;
use feature_drift_audit::csv_io::score_csv;
use feature_drift_audit::metric::DriftConfig;
use feature_drift_audit::pipeline::evaluate_rows;
use feature_drift_audit::synth::{build_bundle, transform_rows};
use std::path::PathBuf;

fn option_value(args: &[String], flag: &str, default: &str) -> String {
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        if arg == flag {
            return iter.next().cloned().unwrap_or_else(|| default.to_string());
        } else if let Some(value) = arg.strip_prefix(&format!("{flag}=")) {
            return value.to_string();
        }
    }
    default.to_string()
}

fn parse_usize(args: &[String], flag: &str, default: usize) -> usize {
    option_value(args, flag, &default.to_string())
        .parse()
        .unwrap_or(default)
}

fn print_help() {
    println!(
        r#"feature-drift-audit 0.1.0

Usage:
  drift-audit acceptance [--output artifacts/acceptance-report.json]
  drift-audit benchmark [--records 1000000] [--dimension 8] [--rounds 5]
                         [--output artifacts/benchmark-report.json]
  drift-audit score-csv --train train.csv --online online.csv --dimension 8
                         [--output report.json]
  drift-audit demo [--output-dir artifacts]
  drift-audit help
"#
    );
}

fn command_acceptance(args: &[String]) -> i32 {
    let output = PathBuf::from(option_value(
        args,
        "--output",
        "artifacts/acceptance-report.json",
    ));
    let report = run_acceptance();
    let (total, passed, failed) = report.counts();
    if let Err(error) = report.write_json_file(&output) {
        eprintln!("failed to write {}: {error}", output.display());
        return 2;
    }
    for check in &report.checks {
        let marker = if check.passed { "PASS" } else { "FAIL" };
        println!("[{marker}] {} - {}", check.name, check.detail);
    }
    println!(
        "acceptance {passed}/{total} passed, {failed} failed -> {}",
        output.display()
    );
    if report.overall_pass() {
        0
    } else {
        1
    }
}

fn command_benchmark(args: &[String]) -> i32 {
    let records = parse_usize(args, "--records", 1_000_000) as u64;
    let dimension = parse_usize(args, "--dimension", 8);
    let rounds = parse_usize(args, "--rounds", 5).max(1);
    let output = PathBuf::from(option_value(
        args,
        "--output",
        "artifacts/benchmark-report.json",
    ));
    let report = run_benchmark(records, dimension, rounds);
    if let Err(error) = report.write_json_file(&output) {
        eprintln!("failed to write {}: {error}", output.display());
        return 2;
    }
    for round in &report.rounds {
        println!(
            "round {}: {:.0} records/s ({:.0} scalar features/s), memory ratio {:.6}, RSS {} kB",
            round.round,
            round.records_per_second,
            round.scalar_features_per_second,
            round.memory_ratio,
            round.peak_rss_kb
        );
    }
    println!(
        "median {:.0} records/s gate {}; memory passed={}; throughput passed={}; report={}",
        report.median_records_per_second,
        report.gate_records_per_second as u64,
        report.memory_passed,
        report.throughput_passed,
        output.display()
    );
    if report.passed {
        0
    } else {
        1
    }
}

fn command_score_csv(args: &[String]) -> i32 {
    let train = PathBuf::from(option_value(args, "--train", "train.csv"));
    let online = PathBuf::from(option_value(args, "--online", "online.csv"));
    let dimension = parse_usize(args, "--dimension", 8);
    let stable_threshold = option_value(args, "--stable-threshold", "0.08")
        .parse()
        .unwrap_or(0.08);
    let watch_threshold = option_value(args, "--watch-threshold", "0.25")
        .parse()
        .unwrap_or(0.25);
    let config = DriftConfig {
        confidence: 0.95,
        stable_threshold,
        watch_threshold,
        minimum_valid_for_interval: 2,
    };

    let report = match score_csv(&train, &online, dimension, &config) {
        Ok(report) => report,
        Err(error) => {
            eprintln!("CSV scoring failed: {error}");
            return 2;
        }
    };

    let output = option_value(args, "--output", "");
    if output.is_empty() {
        print!("{}", report.canonical_json());
    } else {
        let path = PathBuf::from(output);
        if let Err(error) = report.write_json_file(&path) {
            eprintln!("failed to write {}: {error}", path.display());
            return 2;
        }
        println!(
            "status={} verdict={} index={}",
            report.status,
            report.verdict,
            report
                .drift_index
                .map(|value| format!("{value:.9}"))
                .unwrap_or_else(|| "null".to_string())
        );
        println!("report={}", path.display());
    }
    0
}

fn command_demo(args: &[String]) -> i32 {
    let output_dir = PathBuf::from(option_value(args, "--output-dir", "artifacts"));
    std::fs::create_dir_all(&output_dir).ok();
    let bundle = build_bundle(2500);
    let config = DriftConfig::default();

    let stable = evaluate_rows(
        bundle.dimension,
        &bundle.stable_train,
        &bundle.stable_online,
        &config,
    );
    let drift = evaluate_rows(
        bundle.dimension,
        &bundle.drift_train,
        &bundle.drift_online,
        &config,
    );

    stable
        .write_json_file(&output_dir.join("demo-stable-report.json"))
        .ok();
    drift
        .write_json_file(&output_dir.join("demo-drift-report.json"))
        .ok();

    let transformed_train = transform_rows(
        &bundle.drift_train,
        bundle.dimension,
        Some(&bundle.rotation),
        2.3,
    );
    let transformed_online = transform_rows(
        &bundle.drift_online,
        bundle.dimension,
        Some(&bundle.rotation),
        2.3,
    );
    let transformed = evaluate_rows(
        bundle.dimension,
        &transformed_train,
        &transformed_online,
        &config,
    );
    transformed
        .write_json_file(&output_dir.join("demo-rotated-scaled-report.json"))
        .ok();

    println!(
        "stable: status={} verdict={} index={:.9} fingerprint={:016x}",
        stable.status,
        stable.verdict,
        stable.drift_index.unwrap_or(f64::NAN),
        stable.fingerprint()
    );
    println!(
        "drift:  status={} verdict={} index={:.9} fingerprint={:016x}",
        drift.status,
        drift.verdict,
        drift.drift_index.unwrap_or(f64::NAN),
        drift.fingerprint()
    );
    println!(
        "rotated+scaled drift: verdict={} index={:.9}",
        transformed.verdict,
        transformed.drift_index.unwrap_or(f64::NAN)
    );
    println!("reports written under {}", output_dir.display());
    0
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let exit_code = match args.first().map(String::as_str).unwrap_or("help") {
        "acceptance" => command_acceptance(&args[1..]),
        "benchmark" => command_benchmark(&args[1..]),
        "score-csv" => command_score_csv(&args[1..]),
        "demo" => command_demo(&args[1..]),
        "help" | "--help" | "-h" => {
            print_help();
            0
        }
        other => {
            eprintln!("unknown command: {other}");
            print_help();
            2
        }
    };
    std::process::exit(exit_code);
}
