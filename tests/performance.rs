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

fn p99(samples: &mut [Duration]) -> Duration {
    samples.sort_unstable();
    let index = (samples.len() * 99).div_ceil(100).saturating_sub(1);
    samples[index]
}

#[test]
fn release_query_p99_stays_below_250_microseconds() {
    if cfg!(debug_assertions) {
        return;
    }

    const POINTS: usize = 100_000;
    const QUERIES: usize = 5_000;
    let mut rng = Rng(0xfeed_face_cafe_beef);
    let mut set = DynamicPointSet::with_capacity(POINTS);
    for _ in 0..POINTS {
        set.insert(rng.next_f64(), rng.next_f64());
    }
    let rects: Vec<_> = (0..QUERIES)
        .map(|_| {
            let x = rng.next_f64() * 0.8;
            let y = rng.next_f64() * 0.8;
            Rect::new(x, y, x + 0.2, y + 0.2)
        })
        .collect();

    let mut sink = 0usize;
    for &rect in rects.iter().take(100) {
        sink = sink.wrapping_add(set.query(rect).len());
    }
    let mut samples = Vec::with_capacity(QUERIES);
    for &rect in &rects {
        let started = Instant::now();
        let result = set.query(rect);
        samples.push(started.elapsed());
        sink = sink.wrapping_add(result.len());
        black_box(&result);
    }

    let measured = p99(&mut samples);
    println!(
        "query p99 = {:.2} us ({} results checked)",
        measured.as_secs_f64() * 1e6,
        sink
    );
    assert!(
        measured < Duration::from_micros(250),
        "query p99 was {measured:?}"
    );
}
