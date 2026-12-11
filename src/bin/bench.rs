use std::hint::black_box;
use std::time::{Duration, Instant};

use dynamic_pointset::{DynamicPointSet, Rect};

struct Rng(u64);

impl Rng {
    fn next_f64(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 11) as f64) * (1.0 / 9_007_199_254_740_992.0)
    }
}

fn percentile(samples: &mut [Duration], percentile: usize) -> Duration {
    samples.sort_unstable();
    let index = (samples.len() * percentile).div_ceil(100).saturating_sub(1);
    samples[index.min(samples.len() - 1)]
}

fn measure(
    label: &str,
    set: &DynamicPointSet,
    queries: impl Iterator<Item = Rect>,
    sink: &mut usize,
) {
    let mut samples = Vec::new();
    for rect in queries {
        let start = Instant::now();
        let result = set.query(rect);
        let elapsed = start.elapsed();
        *sink = sink.wrapping_add(result.len());
        black_box(&result);
        samples.push(elapsed);
    }
    let p50 = percentile(&mut samples, 50);
    let p99 = percentile(&mut samples, 99);
    let p999 = percentile(&mut samples, 999);
    println!(
        "{label:10} p50={:>8.2} us  p99={:>8.2} us  p99.9={:>8.2} us",
        p50.as_secs_f64() * 1e6,
        p99.as_secs_f64() * 1e6,
        p999.as_secs_f64() * 1e6,
    );
}

fn main() {
    let mut args = std::env::args().skip(1);
    let count: usize = args
        .next()
        .and_then(|value| value.parse().ok())
        .unwrap_or(200_000);
    let query_count: usize = args
        .next()
        .and_then(|value| value.parse().ok())
        .unwrap_or(10_000);

    let mut rng = Rng(0x0123_4567_89ab_cdef);
    let mut set = DynamicPointSet::with_capacity(count);
    let insert_start = Instant::now();
    for _ in 0..count {
        set.insert(rng.next_f64(), rng.next_f64());
    }
    let insert_time = insert_start.elapsed();

    let mut sink = 0usize;
    measure(
        "tiny",
        &set,
        (0..query_count).map(|_| {
            let x = rng.next_f64();
            let y = rng.next_f64();
            Rect::new(x, y, x + 0.0001, y + 0.0001)
        }),
        &mut sink,
    );
    measure(
        "medium",
        &set,
        (0..query_count).map(|_| {
            let x = rng.next_f64() * 0.8;
            let y = rng.next_f64() * 0.8;
            Rect::new(x, y, x + 0.2, y + 0.2)
        }),
        &mut sink,
    );
    measure(
        "large",
        &set,
        (0..(query_count / 10).max(1)).map(|_| {
            let x = rng.next_f64() * 0.5;
            let y = rng.next_f64() * 0.5;
            Rect::new(x, y, x + 0.5, y + 0.5)
        }),
        &mut sink,
    );
    measure(
        "all",
        &set,
        (0..(query_count / 100).max(1)).map(|_| Rect::all()),
        &mut sink,
    );

    println!(
        "points={count} queries={query_count} insert={:.1} ms storage_ratio={:.3} sink={sink}",
        insert_time.as_secs_f64() * 1e3,
        set.storage_ratio()
    );
}
