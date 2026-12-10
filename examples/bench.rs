//! Throughput benchmark: analyzes a large in-memory sample with
//! representative rules and prints GB/s per rule plus per-rule memory.
//!
//! Run with: cargo run --release --example bench

use std::hint::black_box;
use std::time::Instant;
use wildcard_matcher::WildcardRule;

const MIB: usize = 1 << 20;

fn build_sample(size: usize) -> Vec<u8> {
    // Synthetic log traffic with embedded tokens the patterns look for.
    let line = b"2026-12-11T08:15:30Z INFO worker-7 user_4821_session ok\n";
    let mut buf = Vec::with_capacity(size + line.len());
    let mut n = 0usize;
    while buf.len() < size {
        if n.is_multiple_of(977) {
            buf.extend_from_slice(b"2026-12-11T08:15:31Z WARN worker-3 error code 47 retry\n");
        } else if n.is_multiple_of(331) {
            buf.extend_from_slice(b"2026-12-11T08:15:32Z INFO wrote /var/log/app.log\n");
        } else {
            buf.extend_from_slice(line);
        }
        n += 1;
    }
    buf.truncate(size);
    buf
}

fn main() {
    let size = 512 * MIB;
    let sample = build_sample(size);
    // Patterns that force a full scan of the sample: a required segment's
    // anchor byte never occurs, or occurs constantly but never completes a
    // segment, so the search runs to the end of the 512 MiB buffer.
    let full_scan: Vec<&[u8]> = vec![b"*zzq*", b"*zzq*ww?", b"*user_4821_sessionX*zzq"];
    // Patterns that short-circuit (early prefix mismatch, anchored final
    // segment, or an early leftmost alignment). Latency, not throughput.
    let short_circuit: Vec<&[u8]> = vec![
        b"*",
        b"*.log",
        b"error*",
        b"*WARN*err?r*",
        b"user_????_session",
        b"*INFO*worker-7*ok",
        b"2026*zzq",
        b"*user_4821_sessionX",
        b"2026-12-11T08:15:30Z*zzq*ww?",
        b"*session*zzq",
        b"*?*?*?*zzq",
    ];

    println!("sample: {} MiB", size / MIB);
    println!(
        "{:<34} {:>8} {:>12} {:>10}",
        "pattern", "matched", "throughput", "rule bytes"
    );
    let mut all_pass = true;
    for pattern in &full_scan {
        let rule = WildcardRule::compile(pattern).unwrap();
        let mut best = 0.0f64;
        let mut matched = false;
        for _ in 0..4 {
            let start = Instant::now();
            let result = rule.analyze(black_box(&sample));
            let elapsed = start.elapsed().as_secs_f64();
            matched = black_box(result).matched;
            let gbps = size as f64 / elapsed / 1e9;
            if gbps > best {
                best = gbps;
            }
        }
        if best < 1.0 {
            all_pass = false;
        }
        println!(
            "{:<34} {:>8} {:>9.2} GB/s {:>10}",
            String::from_utf8_lossy(pattern),
            matched,
            best,
            rule.memory_bytes()
        );
    }
    println!("--- short-circuit patterns (latency, not full scans) ---");
    for pattern in &short_circuit {
        let rule = WildcardRule::compile(pattern).unwrap();
        let start = Instant::now();
        let mut matched = false;
        for _ in 0..100 {
            matched = black_box(rule.analyze(black_box(&sample))).matched;
        }
        let elapsed = start.elapsed().as_secs_f64() / 100.0;
        println!(
            "{:<34} {:>8} {:>9.1} us  {:>10}",
            String::from_utf8_lossy(pattern),
            matched,
            elapsed * 1e6,
            rule.memory_bytes()
        );
    }
    if !all_pass {
        eprintln!("FAIL: at least one full-scan rule ran below 1 GB/s");
        std::process::exit(1);
    }
    println!("all full-scan rules >= 1 GB/s");
}
