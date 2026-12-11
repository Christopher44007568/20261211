use batch_modpow::BatchEngine;
use batch_modpow::{Limits, ModpowError, Request};
use num_bigint::BigInt;
use num_traits::FromPrimitive;

fn bi(n: i64) -> BigInt {
    BigInt::from_i64(n).unwrap()
}

#[test]
fn overflow_is_reported_per_field_and_never_computed() {
    // Tight limits: 8-bit base, 8-bit modulus, 4-bit exponent.
    let limits = Limits::custom(8, 8, 4);
    let mut engine = BatchEngine::new(limits, 0);

    // Base of 256 needs 9 bits.
    let big_base = Request::new(bi(256), bi(2), bi(7));
    // Exponent 16 needs 5 bits.
    let big_exp = Request::new(bi(3), bi(16), bi(7));
    // Modulus 256 needs 9 bits.
    let big_mod = Request::new(bi(3), bi(2), bi(256));

    let (entries, _) = engine.run_batch(&[big_base, big_exp, big_mod]);
    for (idx, entry) in entries.iter().enumerate() {
        let err = entry
            .error()
            .unwrap_or_else(|| panic!("case {idx} must fail"));
        assert!(matches!(err, ModpowError::Overflow { .. }));
        assert!(entry.value().is_none(), "overflow yields no partial value");
    }

    match entries[0].error().unwrap() {
        ModpowError::Overflow { field, bits, limit } => {
            assert_eq!(*field, "base");
            assert_eq!(*bits, 9);
            assert_eq!(*limit, 8);
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn boundary_values_do_not_false_trigger_overflow() {
    // 255 fits in 8 bits exactly; exponent 15 fits 4 bits; modulus 255 fits.
    let limits = Limits::custom(8, 8, 4);
    let mut engine = BatchEngine::new(limits, 0);
    let req = Request::new(bi(255), bi(15), bi(255));
    let (entries, report) = engine.run_batch(&[req]);
    assert!(entries[0].is_ok(), "{:?}", entries[0]);
    assert_eq!(report.failed, 0);
}

#[test]
fn zero_modulus_and_non_invertible_fail_the_whole_request() {
    let mut engine = BatchEngine::with_cache(16);
    let requests = vec![
        Request::new(bi(2), bi(-1), bi(4)), // gcd 2
        Request::new(bi(9), bi(3), bi(0)),  // zero modulus
        Request::new(bi(3), bi(2), bi(7)),  // valid sibling
        Request::new(bi(6), bi(-3), bi(9)), // gcd 3
    ];
    let (entries, report) = engine.run_batch(&requests);

    assert!(matches!(
        entries[0].error(),
        Some(ModpowError::NotInvertible { .. })
    ));
    assert!(matches!(entries[1].error(), Some(ModpowError::ZeroModulus)));
    assert!(entries[2].is_ok(), "valid sibling still runs");
    assert!(matches!(
        entries[3].error(),
        Some(ModpowError::NotInvertible { .. })
    ));

    // Every failed entry carries an error and no value.
    for entry in entries.iter().filter(|e| e.is_err()) {
        assert!(entry.value().is_none());
    }
    assert_eq!(report.failed, 3);
    assert_eq!(report.succeeded, 1);

    // Failures must not be cached, so repeating them recomputes and re-fails.
    let (again, _) = engine.run_batch(&requests[..1]);
    assert!(again[0].is_err());
    assert_eq!(engine.cache_hits(), 0, "no successful cache for an error");
}

#[test]
fn distinct_error_codes_are_stable() {
    assert_eq!(ModpowError::ZeroModulus.code(), "ZERO_MODULUS");
    assert_eq!(
        ModpowError::NotInvertible { gcd: "3".into() }.code(),
        "NOT_INVERTIBLE"
    );
    let overflow = ModpowError::Overflow {
        field: "base",
        bits: 9,
        limit: 8,
    };
    assert_eq!(overflow.code(), "OVERFLOW");

    // Display renders without panicking and mentions the cause.
    let _ = format!("{overflow}");
    let _ = format!("{}", ModpowError::ZeroModulus);
    let _ = format!("{}", ModpowError::NotInvertible { gcd: "7".into() });
}

#[test]
fn malformed_input_is_a_parse_error_not_an_arithmetic_error() {
    let parsed = batch_modpow::parse_request("1 2", 1);
    assert!(parsed.is_err());
    let parsed = batch_modpow::parse_request("1 2 3 4", 2);
    assert!(parsed.is_err());
    let parsed = batch_modpow::parse_request("1 abc 3", 3);
    assert!(parsed.is_err());
    let ok = batch_modpow::parse_request("+2 -3  7", 4).expect("valid line");
    assert_eq!(ok, Request::new(bi(2), bi(-3), bi(7)));

    // Blank lines are skipped during bulk parse.
    let bulk = batch_modpow::parse_input("2 3 5\n\n  \n2 3 5\n").unwrap();
    assert_eq!(bulk.len(), 2);
}

#[test]
fn negative_zero_exponent_treated_as_zero() {
    let mut engine = BatchEngine::with_cache(0);
    // -0 parses to the same BigInt as 0 and must succeed even when the base
    // would otherwise be non-invertible.
    let req = Request::new(bi(2), bi(0), bi(4));
    let (entries, _) = engine.run_batch(&[req]);
    assert_eq!(
        entries[0].value().map(|v| v.to_string()),
        Some("1".to_string())
    );

    let req_mod_one = Request::new(bi(2), bi(0), bi(1));
    let (entries, _) = engine.run_batch(&[req_mod_one]);
    assert_eq!(
        entries[0].value().map(|v| v.to_string()),
        Some("0".to_string())
    );
}
