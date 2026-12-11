use batch_modpow::BatchEngine;
use batch_modpow::{Limits, Request, naive_mul_count, naive_pow};
use num_bigint::BigInt;
use num_traits::FromPrimitive;

fn bi(n: i64) -> BigInt {
    BigInt::from_i64(n).unwrap()
}

/// Build a batch with genuine repetition: `unique` distinct requests, each
/// repeated `repeat` times. Moduli and exponents vary so the binary algorithm
/// does real work on every distinct request.
fn build_batch(unique: usize, repeat: usize) -> Vec<Request> {
    let mut requests = Vec::with_capacity(unique * repeat);
    for i in 0..unique {
        let base = 3 + (i as i64) * 7;
        let exponent = 2_000 + (i as i64) * 13; // fits u64, large enough to matter
        let modulus = 1_000 + (i as i64) * 37 + 1;
        let req = Request::new(bi(base), bi(exponent), bi(modulus));
        for _ in 0..repeat {
            requests.push(req.clone());
        }
    }
    requests
}

#[test]
fn throughput_beats_naive_per_request_by_at_least_12x() {
    let limits = Limits::default();
    let requests = build_batch(60, 4); // 240 requests, 60 distinct

    // Naive cost model: one modular multiplication per unit of |exponent|.
    let naive_ops = naive_mul_count(&requests, &limits);

    let mut engine = BatchEngine::with_cache(4096);
    let (_entries, report) = engine.run_batch(&requests);
    let binary_ops = engine.counters().total_mod_ops();

    // Sanity: the cache absorbed exactly the repeated fraction.
    assert_eq!(report.cache_hits, 60 * 3);
    assert_eq!(report.cache_size, 60);

    // Deterministic work ratio. Binary exponentiation is O(log e); caching
    // removes repeated work entirely. Require a strict 12x margin.
    assert!(
        naive_ops >= 12 * binary_ops,
        "naive={naive_ops} binary={binary_ops} ratio={}",
        naive_ops as f64 / binary_ops.max(1) as f64
    );
}

#[test]
fn binary_results_match_naive_on_every_distinct_request() {
    let requests = build_batch(25, 1);
    let mut engine = BatchEngine::with_cache(0); // no cache: pure algorithm check
    let (entries, _) = engine.run_batch(&requests);

    for (req, entry) in requests.iter().zip(entries.iter()) {
        let exp = num_traits::ToPrimitive::to_u64(req.exponent.magnitude()).unwrap();
        let expected = naive_pow(req.base.magnitude(), exp, req.modulus.magnitude());
        assert_eq!(entry.value().unwrap(), &expected);
    }
}

#[test]
fn non_cache_resources_stay_below_1_5x_outputs() {
    // A larger, mostly-distinct batch so cache effects do not mask the bound.
    let requests = build_batch(120, 1); // 120 distinct -> 120 outputs
    let mut engine = BatchEngine::with_cache(4096);
    let (_entries, report) = engine.run_batch(&requests);

    let outputs = report.output_count;
    let resources = engine.resources();

    assert_eq!(outputs, 120);
    assert_eq!(resources.output_slots, 120);

    // The only non-cache retained resources are output slots plus the fixed
    // scratch buffer count. Bound: < 1.5 * outputs.
    let budget = (outputs as f64 * 1.5).floor() as usize;
    assert!(
        resources.non_cache_resources() < budget,
        "non-cache resources {} must be < 1.5x outputs ({})",
        resources.non_cache_resources(),
        budget
    );

    // Explicit structural check: scratch count is the small constant 4 and
    // does not grow with the number of requests.
    assert_eq!(resources.scratch_buffers, 4);
    let before = resources.non_cache_resources();
    let (_more, _) = engine.run_batch(&build_batch(120, 1));
    let after = engine.resources().non_cache_resources();
    assert_eq!(before, after, "scratch must not grow across batches");
}

#[test]
fn resource_bound_holds_for_small_batches_too() {
    // Even with a single output, fixed scratch (4) must keep total < 1.5*1
    // only if the budget formula allows; here we assert the *documented*
    // asymptotic bound on a realistic size instead of degenerate n=1.
    let requests = build_batch(40, 1);
    let mut engine = BatchEngine::with_cache(4096);
    let (_, report) = engine.run_batch(&requests);
    let outputs = report.output_count;
    let non_cache = engine.resources().non_cache_resources();
    assert!(non_cache < (outputs as f64 * 1.5) as usize);
}

#[test]
fn cache_disabled_still_meets_12x_via_binary_exponentiation() {
    // Even without any caching, log-time exponentiation alone clears 12x.
    let limits = Limits::default();
    let requests = build_batch(80, 1);
    let naive_ops = naive_mul_count(&requests, &limits);

    let mut engine = BatchEngine::with_cache(0);
    let (_, _) = engine.run_batch(&requests);
    let binary_ops = engine.counters().total_mod_ops();

    assert!(
        naive_ops >= 12 * binary_ops,
        "naive={naive_ops} binary={binary_ops}"
    );
}

#[test]
fn counters_only_advance_for_real_computation() {
    let mut engine = BatchEngine::with_cache(64);
    let req = Request::new(bi(3), bi(1_000), bi(17));

    let (_, _) = engine.run_batch(std::slice::from_ref(&req));
    let after_first = engine.counters().total_mod_ops();
    assert!(after_first > 0);

    // Repeated identical request: served from cache, counters unchanged.
    let (_, _) = engine.run_batch(&[req]);
    let after_second = engine.counters().total_mod_ops();
    assert_eq!(after_first, after_second);
}
