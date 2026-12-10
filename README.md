# 20261211

Repository initialized for 20261211.

## wildcard-matcher

Byte-oriented wildcard matching with per-sample diagnostics.

### Pattern syntax

- `*` matches any byte sequence, including the empty sequence. Consecutive
  `*` collapse into one without changing semantics.
- `?` matches exactly one arbitrary byte.
- `\` escapes the next byte into a literal (`\*`, `\?`, `\\`). A dangling
  trailing `\` is a per-rule compile error carrying its exact byte position.

### Per-sample results

`WildcardRule::analyze` returns a `MatchResult`:

- `matched` — the whole sample is in the pattern's language.
- `longest_prefix` — the longest leading slice of the sample that could be
  extended into a full match.
- `first_invalid` — index of the first byte after which no matching string
  starts with the consumed prefix; `None` when the whole sample is still an
  acceptable prefix.

The exact per-byte definition lives in `src/reference.rs`; the optimized
engine is differentially tested against it on crafted, randomized, and
multi-hundred-KB samples.

### Guarantees

- Throughput: full-scan patterns run at 10–20 GB/s on a 512 MiB sample
  (`cargo run --release --example bench`), far above the 1 GB/s floor.
  Patterns that can be decided by an anchored prefix/suffix check finish in
  nanoseconds regardless of sample length.
- Memory: every compiled rule owns less than 64 KiB (`memory_bytes()`).
  Patterns expanding past 30,000 tokens are rejected to preserve the bound.
- Isolation: rules hold no matching state. Batch evaluation, repeated runs,
  and interleaved samples cannot contaminate each other, and a compile error
  in one rule never affects its neighbours. Empty patterns and all-wildcard
  patterns are distinct rules with distinct results.

### Usage

```rust
use wildcard_matcher::{RuleSet, WildcardRule};

let rule = WildcardRule::compile(b"*.log").unwrap();
let r = rule.analyze(b"app.log");
assert!(r.matched);

let set = RuleSet::compile([b"*.log", &b"bad\\"[..], b"*"]);
let batch = set.analyze_batch(&[&b"x.log"[..], b"y.txt"]);
assert!(batch[0][0].as_ref().unwrap().matched);
assert!(batch[1][0].as_ref().is_err()); // rule 1 failed to compile
assert!(batch[1][2].as_ref().unwrap().matched); // rule 2 unaffected
```

### Testing

```sh
cargo test            # differential + isolation + memory + stability tests
cargo test --release  # same, optimized
cargo run --release --example bench
```
