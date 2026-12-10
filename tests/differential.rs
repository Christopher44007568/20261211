//! Differential tests: the optimized engine must agree with the per-byte
//! exact reference on matched / longest_prefix / first_invalid for every
//! crafted and randomized (pattern, sample) pair.

use wildcard_matcher::MatchResult;
use wildcard_matcher::WildcardRule;
use wildcard_matcher::reference;

/// Deterministic xorshift RNG so failures reproduce exactly.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

fn check(pattern: &[u8], sample: &[u8]) {
    let expected = reference::analyze(pattern, sample).expect("valid pattern");
    let rule = WildcardRule::compile(pattern).expect("valid pattern");
    let got = rule.analyze(sample);
    assert_eq!(
        got,
        expected,
        "mismatch for pattern {:?} sample {:?}",
        String::from_utf8_lossy(pattern),
        String::from_utf8_lossy(sample)
    );
    assert_eq!(rule.is_match(sample), expected.matched);
}

#[test]
fn crafted_cases_match_reference() {
    let patterns: Vec<&[u8]> = vec![
        b"",
        b"*",
        b"**",
        b"***",
        b"?",
        b"??",
        b"a",
        b"abc",
        b"a?c",
        b"a*c",
        b"*a",
        b"a*",
        b"*a*",
        b"*a*b*",
        b"a*b*c",
        b"a**b",
        b"*?*",
        b"?*?",
        b"a?*?b",
        b"\\*",
        b"\\?",
        b"\\\\",
        b"a\\*b",
        b"\\a",
        b"foo*bar*baz",
        b"*foo*bar*",
        b"*.log",
        b"error*",
        b"a*a*a*a*b",
        b"????*????",
        b"*????",
        b"????*",
    ];
    let samples: Vec<&[u8]> = vec![
        b"",
        b"a",
        b"b",
        b"ab",
        b"abc",
        b"abcd",
        b"aaa",
        b"aaaaab",
        b"foo",
        b"foobar",
        b"fooXbarYbaz",
        b"x.log",
        b".log",
        b"error: disk full",
        b"\\",
        b"*",
        b"?",
        b"a*b",
        b"error",
    ];
    for p in &patterns {
        for s in &samples {
            check(p, s);
        }
    }
}
#[test]
fn empty_and_all_wild_rules_are_distinguishable() {
    let empty = WildcardRule::compile(b"").unwrap();
    let wild = WildcardRule::compile(b"*").unwrap();
    let wilds = WildcardRule::compile(b"***").unwrap();

    // On the empty sample both match, but they are different rules.
    assert!(empty.analyze(b"").matched);
    assert!(wild.analyze(b"").matched);

    // On any non-empty sample their results diverge completely.
    let e = empty.analyze(b"x");
    let w = wild.analyze(b"x");
    assert_ne!(e, w);
    assert_eq!(
        e,
        MatchResult {
            matched: false,
            longest_prefix: 0,
            first_invalid: Some(0),
        }
    );
    assert_eq!(
        w,
        MatchResult {
            matched: true,
            longest_prefix: 1,
            first_invalid: None,
        }
    );
    // Collapsed consecutive stars behave exactly like a single star.
    assert_eq!(
        wilds.analyze(b"anything at all"),
        wild.analyze(b"anything at all")
    );
}

#[test]
fn random_small_cases_match_reference() {
    let mut rng = Rng(0x1234_5678_9abc_def1);
    let pattern_alphabet: &[u8] = b"aab*?\\c";
    let sample_alphabet: &[u8] = b"aabc*?\\";
    for _ in 0..30_000 {
        let plen = rng.below(13);
        let mut pattern = Vec::with_capacity(plen);
        for _ in 0..plen {
            pattern.push(pattern_alphabet[rng.below(pattern_alphabet.len())]);
        }
        let slen = rng.below(40);
        let mut sample = Vec::with_capacity(slen);
        for _ in 0..slen {
            sample.push(sample_alphabet[rng.below(sample_alphabet.len())]);
        }
        // Skip invalid patterns here; error handling is tested separately.
        if reference::analyze(&pattern, &sample).is_err() {
            continue;
        }
        check(&pattern, &sample);
    }
}

#[test]
fn random_full_byte_range_matches_reference() {
    let mut rng = Rng(0xdead_beef_cafe_f00d);
    for _ in 0..3_000 {
        let plen = rng.below(10);
        let mut pattern = Vec::with_capacity(plen);
        for _ in 0..plen {
            // Mostly wildcards and escapes, sometimes arbitrary bytes.
            pattern.push(match rng.below(4) {
                0 => b'*',
                1 => b'?',
                2 => b'\\',
                _ => rng.below(256) as u8,
            });
        }
        let slen = rng.below(30);
        let sample: Vec<u8> = (0..slen).map(|_| rng.below(256) as u8).collect();
        if reference::analyze(&pattern, &sample).is_err() {
            continue;
        }
        check(&pattern, &sample);
    }
}

#[test]
fn long_samples_match_reference() {
    let mut rng = Rng(0x0bad_5eed_0bad_5eed);
    let patterns: Vec<&[u8]> = vec![
        b"*",
        b"a*",
        b"*b",
        b"*a*b*",
        b"ab*ba*ab",
        b"a?*?z",
        b"nomatch*at*all",
        b"?????????",
    ];
    for (round, pattern) in patterns.iter().enumerate() {
        // A few hundred KB per case keeps the O(n*m) reference fast in debug.
        let n = 200_000 + 37_891 * round;
        let mut sample = Vec::with_capacity(n);
        for _ in 0..n {
            // Heavy 'a'/'b' bias creates long partial matches.
            sample.push(b"aabz"[rng.below(4)]);
        }
        check(pattern, &sample);
        // Also a uniform-byte run, the classic worst case for stability.
        let flat = vec![b'a'; n];
        check(pattern, &flat);
    }
}

#[test]
fn segment_rich_patterns_on_medium_samples_match_reference() {
    let mut rng = Rng(0x5eed_5eed_5eed_5eed);
    for _ in 0..400 {
        // Patterns with many segments and wildcards of every kind.
        let plen = 1 + rng.below(30);
        let mut pattern = Vec::with_capacity(plen);
        for _ in 0..plen {
            pattern.push(match rng.below(6) {
                0 | 1 => b'*',
                2 => b'?',
                3 => b'\\',
                _ => b"aab"[rng.below(3)],
            });
        }
        // Samples of a few KB with long runs of 'a' to stress alignment.
        let slen = 1_000 + rng.below(4_000);
        let mut sample = Vec::with_capacity(slen);
        while sample.len() < slen {
            let run = 1 + rng.below(64);
            let byte = b"aab\\*?"[rng.below(6)];
            sample.extend(std::iter::repeat_n(byte, run.min(slen - sample.len())));
        }
        if reference::analyze(&pattern, &sample).is_err() {
            continue;
        }
        check(&pattern, &sample);
    }
}

#[test]
fn first_invalid_positions_are_exact() {
    let cases: Vec<(&[u8], &[u8], Option<usize>)> = vec![
        (b"abc", b"abd", Some(2)),
        (b"abc", b"ab", None),
        (b"abc", b"abcd", Some(3)),
        (b"", b"x", Some(0)),
        (b"", b"", None),
        (b"a?c", b"axd", Some(2)),
        (b"a*c", b"axc", None),
        (b"a*c", b"ax", None),
        (b"\\*", b"*", None),
        (b"\\*", b"x", Some(0)),
    ];
    for (pattern, sample, first_invalid) in cases {
        let rule = WildcardRule::compile(pattern).unwrap();
        let got = rule.analyze(sample);
        assert_eq!(
            got.first_invalid, first_invalid,
            "pattern {pattern:?} sample {sample:?}"
        );
        assert_eq!(got.longest_prefix, first_invalid.unwrap_or(sample.len()));
    }
}
