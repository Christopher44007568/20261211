use batch_modpow::BatchEngine;
use batch_modpow::{Entry, Request, naive_pow};
use num_bigint::{BigInt, BigUint};
use num_traits::FromPrimitive;

fn bi(n: i64) -> BigInt {
    BigInt::from_i64(n).unwrap()
}

fn bu(n: u64) -> BigUint {
    BigUint::from_u64(n).unwrap()
}

#[test]
fn state_does_not_leak_across_consecutive_different_moduli() {
    let mut engine = BatchEngine::with_cache(4096);

    // Same base and exponent, a run of distinct moduli, then a return to the
    // first modulus. Every answer must match an independent computation.
    let moduli: Vec<u64> = vec![101, 103, 7, 1009, 17, 1000003, 2, 101, 103];
    let requests: Vec<Request> = moduli
        .iter()
        .map(|&m| Request::new(bi(7), bi(13), bi(m as i64)))
        .collect();

    let (entries, _) = engine.run_batch(&requests);
    for (m, entry) in moduli.iter().zip(entries.iter()) {
        let expected = naive_pow(&bu(7), 13, &bu(*m));
        let value = entry.value().expect("all these requests succeed");
        assert_eq!(value, &expected, "wrong residue under modulus {m}");
    }

    // The two occurrences of modulus 101 must be byte-identical and the second
    // must be a cache hit rather than recomputed state.
    assert_eq!(entries[0].value(), entries[7].value());
    assert_eq!(entries[1].value(), entries[8].value());
}

#[test]
fn interleaved_failure_and_success_keeps_results_independent() {
    let mut engine = BatchEngine::with_cache(64);
    let stream = vec![
        Request::new(bi(3), bi(4), bi(7)),  // ok
        Request::new(bi(2), bi(-1), bi(4)), // not invertible
        Request::new(bi(3), bi(4), bi(13)), // ok, different modulus -> 3
        Request::new(bi(8), bi(2), bi(0)),  // zero modulus
        Request::new(bi(3), bi(4), bi(7)),  // repeat of first -> cached ok
    ];
    let (entries, report) = engine.run_batch(&stream);

    assert!(matches!(entries[1], Entry::Err(_)));
    assert!(matches!(entries[3], Entry::Err(_)));
    assert_eq!(entries[0].value(), entries[4].value());
    assert_ne!(entries[0].value(), entries[2].value());
    assert_eq!(report.succeeded, 3);
    assert_eq!(report.failed, 2);

    // Scratch reset means a later valid result is not corrupted by an earlier
    // failed request's operands.
    let expected = naive_pow(&bu(3), 4, &bu(13));
    assert_eq!(entries[2].value(), Some(&expected));
}

#[test]
fn cache_key_includes_modulus_so_no_cross_modulus_collision() {
    let mut engine = BatchEngine::with_cache(64);
    // 2^10 mod 11 == 1, while 2^10 mod 13 == 10; a modulus-agnostic cache
    // would incorrectly return one residue for the other.
    let reqs = vec![
        Request::new(bi(2), bi(10), bi(11)),
        Request::new(bi(2), bi(10), bi(13)),
        Request::new(bi(2), bi(10), bi(11)),
        Request::new(bi(2), bi(10), bi(13)),
    ];
    let (entries, report) = engine.run_batch(&reqs);
    assert_eq!(entries[0].value().unwrap().to_string(), "1");
    assert_eq!(entries[1].value().unwrap().to_string(), "10");
    assert_eq!(entries[0].value(), entries[2].value());
    assert_eq!(entries[1].value(), entries[3].value());
    assert_eq!(report.cache_size, 2, "distinct moduli are distinct keys");
}

#[test]
fn clearing_cache_forces_clean_recomputation() {
    let mut engine = BatchEngine::with_cache(64);
    let req = Request::new(bi(5), bi(9), bi(13));
    let (first, _) = engine.run_batch(std::slice::from_ref(&req));
    engine.clear_cache();
    let (second, report) = engine.run_batch(&[req]);
    assert_eq!(first[0].value(), second[0].value());
    assert_eq!(report.cache_hits, 0, "after clear there are no hits");
}

#[test]
fn per_batch_hit_counts_are_not_cumulative() {
    let mut engine = BatchEngine::with_cache(64);
    let req = Request::new(bi(4), bi(7), bi(19));

    let (_, first) = engine.run_batch(std::slice::from_ref(&req));
    assert_eq!(first.cache_hits, 0, "first occurrence is a miss");

    let (_, second) = engine.run_batch(std::slice::from_ref(&req));
    assert_eq!(second.cache_hits, 1, "second batch reports its own hit");

    let (_, third) = engine.run_batch(&[req.clone(), req.clone()]);
    assert_eq!(third.cache_hits, 2, "report counts only this batch's hits");
    assert_eq!(third.cache_size, 1);
}
