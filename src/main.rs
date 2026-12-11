use std::io::{self, Read};
use std::process::ExitCode;

use batch_modpow::{BatchEngine, Entry, Limits, parse_input};

fn print_usage() {
    eprintln!(
        "batch_modpow - batch modular exponentiation\n\n\
USAGE:\n  batch_modpow [CACHE_CAPACITY] < requests.txt\n\n\
INPUT (one request per line):\n  base exponent modulus\n\n\
OUTPUT (one line per request, order preserved):\n  OK <residue>\n  ERR <OVERFLOW|ZERO_MODULUS|NOT_INVERTIBLE> <detail>\n"
    );
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "-h" || a == "--help") {
        print_usage();
        return ExitCode::SUCCESS;
    }

    let cache_capacity = match args.get(1) {
        None => 100_000,
        Some(raw) => match raw.parse::<usize>() {
            Ok(cap) => cap,
            Err(_) => {
                eprintln!("invalid CACHE_CAPACITY '{raw}'");
                return ExitCode::FAILURE;
            }
        },
    };

    let mut input = String::new();
    if let Err(e) = io::stdin().read_to_string(&mut input) {
        eprintln!("failed to read stdin: {e}");
        return ExitCode::FAILURE;
    }

    let requests = match parse_input(&input) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("parse error: {e}");
            return ExitCode::FAILURE;
        }
    };

    let mut engine = BatchEngine::new(Limits::default(), cache_capacity);
    let (entries, report) = engine.run_batch(&requests);

    for entry in &entries {
        match entry {
            Entry::Ok(value) => println!("OK {value}"),
            Entry::Err(err) => println!("ERR {} {err}", err.code()),
        }
    }

    eprintln!(
        "[report] total={total} ok={ok} err={err} cache_hits={hits} cache_size={size}",
        total = report.total,
        ok = report.succeeded,
        err = report.failed,
        hits = report.cache_hits,
        size = report.cache_size
    );

    // Request-level failures are normal computed results, not a process error.
    ExitCode::SUCCESS
}
