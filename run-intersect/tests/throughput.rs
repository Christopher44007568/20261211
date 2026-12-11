use run_intersect::intersect_sorted_runs;
use std::time::Instant;

fn make_run(seed: u64, n: usize) -> Vec<i64> {
    let mut state = seed | 1;
    let mut run = Vec::with_capacity(n);
    let mut value = 0i64;
    while run.len() < n {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        value += (state % 4) as i64;
        run.push(value);
    }
    run
}

/// Requires >= 3 GiB/s of input scanned. Run with:
/// `cargo test --release -- --ignored`
#[test]
#[ignore]
fn throughput_at_least_3gb_per_sec() {
    let n = 8_000_000;
    let a = make_run(0xA5A5, n);
    let b = make_run(0x5A5A, n);
    let c = make_run(0x1234_5678, n);
    let total_bytes = (a.len() + b.len() + c.len()) * 8;
    let warm = intersect_sorted_runs(&[&a, &b, &c]);
    assert!(!warm.is_empty());
    let mut best = f64::INFINITY;
    for _ in 0..5 {
        let start = Instant::now();
        let r = intersect_sorted_runs(&[&a, &b, &c]);
        let elapsed = start.elapsed().as_secs_f64();
        assert!(!r.is_empty());
        best = best.min(elapsed);
    }
    let gib = total_bytes as f64 / (1 << 30) as f64;
    let rate = gib / best;
    eprintln!(
        "scanned {:.1} MiB in {:.2} ms -> {:.2} GiB/s",
        total_bytes as f64 / (1 << 20) as f64,
        best * 1e3,
        rate
    );
    assert!(rate >= 3.0, "throughput {rate:.2} GiB/s below 3 GiB/s");
}
