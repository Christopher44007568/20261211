use batch_modpow::{Limits, ModpowError, Request};
use num_bigint::BigInt;
use num_traits::ToPrimitive;
use serde_json::Value;

use batch_modpow::BatchEngine;

#[derive(Debug)]
struct Vector {
    base: BigInt,
    exponent: BigInt,
    modulus: BigInt,
    kind: String,
    result: Option<String>,
    gcd: Option<String>,
    note: String,
}

fn load_vectors() -> Vec<Vector> {
    let raw = include_str!("reference_vectors.json");
    let json: Value = serde_json::from_str(raw).expect("reference vectors must parse");
    json.as_array()
        .expect("vectors are a JSON array")
        .iter()
        .map(|item| Vector {
            base: item["b"].as_str().unwrap().parse().unwrap(),
            exponent: item["e"].as_str().unwrap().parse().unwrap(),
            modulus: item["m"].as_str().unwrap().parse().unwrap(),
            kind: item["kind"].as_str().unwrap().to_string(),
            result: item.get("r").and_then(|v| v.as_str()).map(str::to_string),
            gcd: item.get("gcd").and_then(|v| v.as_str()).map(str::to_string),
            note: item["note"].as_str().unwrap().to_string(),
        })
        .collect()
}

#[test]
fn matches_high_precision_reference_for_every_vector() {
    let vectors = load_vectors();
    let requests: Vec<Request> = vectors
        .iter()
        .map(|v| Request::new(v.base.clone(), v.exponent.clone(), v.modulus.clone()))
        .collect();

    let mut engine = BatchEngine::new(Limits::default(), 1024);
    let (entries, report) = engine.run_batch(&requests);

    assert_eq!(entries.len(), vectors.len(), "one entry per request");
    assert_eq!(report.total, vectors.len());

    let mut ok = 0usize;
    let mut err = 0usize;
    for (vector, entry) in vectors.iter().zip(entries.iter()) {
        match vector.kind.as_str() {
            "OK" => {
                ok += 1;
                let expected = vector.result.as_ref().expect("OK vector carries a result");
                let value = entry
                    .value()
                    .unwrap_or_else(|| panic!("{} expected OK, got {entry:?}", vector.note));
                assert_eq!(
                    &value.to_string(),
                    expected,
                    "residue mismatch on: {}",
                    vector.note
                );
                // Canonical range: 0 <= r < |m|.
                let mod_mag = vector.modulus.magnitude();
                assert!(value < mod_mag, "residue outside 0..|m| on {}", vector.note);
            }
            "ZERO_MODULUS" => {
                err += 1;
                assert!(entry.value().is_none(), "zero modulus must have no value");
                assert_eq!(
                    entry.error(),
                    Some(&ModpowError::ZeroModulus),
                    "{}",
                    vector.note
                );
            }
            "NOT_INVERTIBLE" => {
                err += 1;
                assert!(
                    entry.value().is_none(),
                    "invertibility failure has no value"
                );
                match entry.error() {
                    Some(ModpowError::NotInvertible { gcd }) => {
                        assert_eq!(
                            Some(gcd.as_str()),
                            vector.gcd.as_deref(),
                            "gcd payload mismatch on {}",
                            vector.note
                        );
                        assert!(
                            gcd.parse::<BigInt>().unwrap() > BigInt::from(1),
                            "non-invertibility needs gcd > 1"
                        );
                    }
                    other => panic!("{} expected NotInvertible, got {other:?}", vector.note),
                }
            }
            other => panic!("unknown vector kind {other}"),
        }
    }

    assert_eq!(report.succeeded, ok);
    assert_eq!(report.failed, err);
    assert_eq!(report.output_count, ok, "outputs count only successes");
}

#[test]
fn repeated_requests_are_served_from_cache() {
    let vectors = load_vectors();
    let target = vectors
        .iter()
        .find(|v| v.note == "repeat target A")
        .expect("repeat target present");
    let req = Request::new(
        target.base.clone(),
        target.exponent.clone(),
        target.modulus.clone(),
    );

    let mut engine = BatchEngine::with_cache(128);
    let batch = vec![req.clone(); 6];
    let (entries, report) = engine.run_batch(&batch);

    let expected = target.result.as_ref().unwrap();
    for entry in &entries {
        assert_eq!(entry.value().unwrap().to_string(), *expected);
    }
    // First call computes, the remaining five are cache hits.
    assert_eq!(report.cache_hits, 5);
    assert_eq!(report.cache_size, 1);
    assert!(engine.cache_hits().to_u64().unwrap() >= 5);
}
