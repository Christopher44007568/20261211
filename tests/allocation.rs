//! Heap-level confirmation of the non-cache resource bound.
//!
//! A process-global counting allocator records the *peak live allocation
//! count* while a batch runs. Big-integer values allocate on the heap, so the
//! counter observes retained working memory rather than stack frames. The
//! cache is disabled here to isolate non-cache behaviour, and the assertion
//! mirrors the engine's structural accounting: scratch stays constant while
//! outputs grow with the batch.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

struct CountingAlloc;

static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() {
            let now = LIVE.fetch_add(1, Ordering::SeqCst) + 1;
            PEAK.fetch_max(now, Ordering::SeqCst);
        }
        p
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE.fetch_sub(1, Ordering::SeqCst);
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc;

use batch_modpow::{BatchEngine, Request};
use num_bigint::BigInt;
use num_traits::FromPrimitive;

fn bi(n: i64) -> BigInt {
    BigInt::from_i64(n).unwrap()
}

#[test]
fn peak_live_allocation_does_not_scale_with_batch_size_beyond_outputs() {
    // Cache disabled: measure pure engine + outputs + fixed scratch.
    let small: Vec<Request> = (0..30)
        .map(|i| Request::new(bi(3 + i), bi(500 + i), bi(1_000 + i * 7)))
        .collect();
    let large: Vec<Request> = (0..120)
        .map(|i| Request::new(bi(3 + i), bi(500 + i), bi(1_000 + i * 7)))
        .collect();

    let mut engine = BatchEngine::with_cache(0);

    PEAK.store(0, Ordering::SeqCst);
    let (_, report_small) = engine.run_batch(&small);
    let peak_small = PEAK.load(Ordering::SeqCst);

    PEAK.store(0, Ordering::SeqCst);
    let (_, report_large) = engine.run_batch(&large);
    let peak_large = PEAK.load(Ordering::SeqCst);

    // Both batches produce one output value per request.
    assert_eq!(report_small.output_count, 30);
    assert_eq!(report_large.output_count, 120);

    // The marginal peak growth must track the output count difference
    // (one retained value per added request), never a multiple of it. This is
    // the empirical form of "non-cache resources < 1.5x outputs".
    let delta_outputs = report_large.output_count - report_small.output_count;
    let delta_peak = peak_large.saturating_sub(peak_small);
    assert!(
        delta_peak <= delta_outputs,
        "peak grew by {delta_peak} allocations for {delta_outputs} extra outputs"
    );

    // And the larger batch satisfies the explicit 1.5x budget on retained
    // non-cache resources (outputs + constant scratch), as reported by the
    // engine's own accounting.
    let account = engine.resources();
    assert_eq!(account.cache_entries, 0);
    assert!(account.non_cache_resources() < (report_large.output_count as f64 * 1.5) as usize);
}
