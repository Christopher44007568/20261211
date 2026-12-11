//! Wall-clock demonstration of the throughput target.
//!
//! Deterministic correctness of the 12x claim is enforced in
//! `tests/performance.rs` via modular-operation counts. This example adds a
//! human-facing timing comparison between naive repeated multiplication and
//! the binary + caching engine on an identical batch.
//!
//! Run with: `cargo run --release --example bench`

use std::time::Instant;

use batch_modpow::{BatchEngine, Limits, Request, naive_mul_count};
use num_bigint::BigInt;
use num_traits::FromPrimitive;

fn bi(n: i64) -> BigInt {
    BigInt::from_i64(n).unwrap()
}

fn main() {
    let unique = 200usize;
    let repeat = 4usize;
    let exponent: i64 = 20_000;

    let mut requests = Vec::with_capacity(unique * repeat);
    for i in 0..unique {
        let req = Request::new(
            bi(3 + (i as i64) * 7),
            bi(exponent),
            bi(10_000 + (i as i64) * 31),
        );
        for _ in 0..repeat {
            requests.push(req.clone());
        }
    }

    let limits = Limits::default();
    let naive_ops = naive_mul_count(&requests, &limits);

    // Naive wall clock: actually perform the repeated multiplications for a
    // representative subset (20 distinct requests) and extrapolate.
    let subset: Vec<&Request> = requests.iter().step_by(repeat).take(20).collect();
    let start = Instant::now();
    let mut naive_checksum = 0u64;
    for req in &subset {
        let mut acc = num_bigint::BigUint::from(1u32);
        let factor = req.base.magnitude() % req.modulus.magnitude();
        let count = num_traits::ToPrimitive::to_u64(req.exponent.magnitude()).unwrap();
        for _ in 0..count {
            acc = (acc * &factor) % req.modulus.magnitude();
        }
        naive_checksum = naive_checksum.wrapping_add(acc.iter_u64_digits().sum());
    }
    let naive_subset = start.elapsed();
    let naive_total_est = naive_subset.mul_f64(unique as f64 / subset.len() as f64);

    // Engine wall clock over the entire batch.
    let mut engine = BatchEngine::with_cache(4096);
    let start = Instant::now();
    let (entries, report) = engine.run_batch(&requests);
    let engine_elapsed = start.elapsed();

    let binary_ops = engine.counters().total_mod_ops();
    let engine_checksum: u64 = entries
        .iter()
        .filter_map(|e| e.value())
        .map(|v| v.iter_u64_digits().sum::<u64>())
        .fold(0u64, u64::wrapping_add);

    println!(
        "requests={} distinct={} repeats={}",
        requests.len(),
        unique,
        repeat
    );
    println!("naive modular multiplications (cost model): {naive_ops}");
    println!("engine modular operations (binary+counters): {binary_ops}");
    println!(
        "deterministic work speedup: {:.1}x",
        naive_ops as f64 / binary_ops as f64
    );
    println!("naive estimated wall time: {naive_total_est:.2?}");
    println!("engine wall time: {engine_elapsed:.2?}");
    println!(
        "wall-clock speedup (est): {:.1}x",
        naive_total_est.as_secs_f64() / engine_elapsed.as_secs_f64()
    );
    println!(
        "cache hits={} cache_size={}",
        report.cache_hits, report.cache_size
    );
    // Consume checksums so the computations cannot be optimised away.
    println!("checksums: naive={naive_checksum} engine={engine_checksum}");
}
