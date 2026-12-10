//! Batch, isolation, memory, and stability requirements.

use wildcard_matcher::{MatchResult, RuleError, RuleSet, WildcardRule, reference};

fn patterns_with_error() -> Vec<&'static [u8]> {
    vec![
        b"*.log",  // 0: valid
        b"error*", // 1: valid
        b"bad\\",  // 2: invalid, dangling escape
        b"*",      // 3: valid all-wildcard, right after the error
        b"",       // 4: valid empty pattern
        b"a?c*",   // 5: valid
    ]
}

#[test]
fn error_does_not_leak_into_following_rules() {
    let set = RuleSet::compile(patterns_with_error());
    assert_eq!(set.rule_count(), 6);
    assert!(matches!(
        set.rule_error(2),
        Some(RuleError::TrailingEscape { pos: 3 })
    ));

    // The rule right after the error matches exactly as if compiled alone.
    let solo = WildcardRule::compile(b"*").unwrap();
    for sample in [&b""[..], &b"x"[..], &b"anything"[..]] {
        assert_eq!(set.analyze(3, sample).unwrap(), solo.analyze(sample));
    }
    // Rules before the error are unaffected too.
    assert!(set.analyze(0, b"x.log").unwrap().matched);
    assert!(!set.analyze(0, b"x.txt").unwrap().matched);
    // The errored rule itself reports the error on every sample.
    assert!(matches!(
        set.analyze(2, b"anything"),
        Err(RuleError::TrailingEscape { pos: 3 })
    ));
    // Out-of-range indices are reported, never panic or alias another rule.
    assert!(matches!(
        set.analyze(6, b"x"),
        Err(RuleError::RuleIndexOutOfBounds { index: 6 })
    ));
}

#[test]
fn batch_results_equal_individual_results() {
    let set = RuleSet::compile(patterns_with_error());
    let samples: Vec<&[u8]> = vec![
        b"",
        b"x.log",
        b"y.txt",
        b"error: disk full",
        b"abc",
        b"axcdef",
    ];
    let batch = set.analyze_batch(&samples);
    assert_eq!(batch.len(), samples.len());
    for (per_sample, sample) in batch.iter().zip(samples.iter()) {
        assert_eq!(per_sample.len(), set.rule_count());
        for (i, got) in per_sample.iter().enumerate() {
            // Numbering is scoped per sample: batch[s][i] must equal the
            // individually computed result for rule i on sample s.
            assert_eq!(*got, set.analyze(i, sample), "rule {i} sample {sample:?}");
        }
    }
}

#[test]
fn repeated_batches_are_stable() {
    let set = RuleSet::compile(patterns_with_error());
    // Long, adversarial samples: uniform runs and near-matches.
    let long_a = vec![b'a'; 1_000_000];
    let mut long_log = vec![b'z'; 500_000];
    long_log.extend_from_slice(b".log");
    let samples: Vec<&[u8]> = vec![&long_a, &long_log, b"", b"error"];
    let first = set.analyze_batch(&samples);
    for _ in 0..3 {
        assert_eq!(first, set.analyze_batch(&samples));
    }
    // Interleaving other work between calls must not change outcomes.
    let _ = set.analyze(1, b"unrelated sample");
    assert_eq!(first, set.analyze_batch(&samples));
}

#[test]
fn per_rule_memory_is_under_64kib() {
    let cases: Vec<Vec<u8>> = vec![
        b"".to_vec(),
        b"*".to_vec(),
        b"*.log".to_vec(),
        b"a?b*c*d?e".to_vec(),
        vec![b'a'; 10_000],
        vec![b'?'; 20_000],
        // Maximum-size pattern: 30000 tokens after collapsing the stars.
        [vec![b'a'; 14_999], vec![b'*'], vec![b'b'; 15_000]].concat(),
    ];
    for pattern in &cases {
        let rule = WildcardRule::compile(pattern).unwrap();
        assert!(
            rule.memory_bytes() < 64 * 1024,
            "rule of {} tokens uses {} bytes",
            rule.token_count(),
            rule.memory_bytes()
        );
    }
    // Beyond the token cap the rule is rejected, so the budget always holds.
    let huge = vec![b'a'; 40_000];
    assert!(matches!(
        WildcardRule::compile(&huge),
        Err(RuleError::PatternTooLong { .. })
    ));
}

#[test]
fn trailing_escape_position_is_exact() {
    for (pattern, pos) in [
        (&b"\\"[..], 0),
        (&b"ab\\"[..], 2),
        (&b"a\\*b\\"[..], 4),
        (&b"\\\\\\"[..], 2), // escaped backslash, then a dangling one
    ] {
        match WildcardRule::compile(pattern) {
            Err(RuleError::TrailingEscape { pos: p }) => assert_eq!(p, pos),
            other => panic!("expected TrailingEscape at {pos}, got {other:?}"),
        }
        // The reference agrees on error positions.
        assert!(matches!(
            reference::analyze(pattern, b""),
            Err(RuleError::TrailingEscape { pos: p }) if p == pos
        ));
    }
}

#[test]
fn escaped_backslash_matches_literal() {
    let rule = WildcardRule::compile(b"\\\\").unwrap();
    assert_eq!(
        rule.analyze(b"\\"),
        MatchResult {
            matched: true,
            longest_prefix: 1,
            first_invalid: None,
        }
    );
    assert!(!rule.analyze(b"a").matched);
}
