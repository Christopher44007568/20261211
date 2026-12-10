# commit-graph-stream

Streaming, bounded-memory parser for Git `commit-graph` files (format v1,
SHA-1 and SHA-256). The parser is an incremental state machine: feed
arbitrary byte slices in, receive a stream of events out.

## Guarantees

- **Segmentation-independent**: commit ids, parent order, generation values
  and corruption offsets are identical for any input chunking (1 byte at a
  time or the whole file at once).
- **Bounded state**: a fixed 64-byte record buffer, the chunk table
  (≤ 255 entries) and one 8-byte queue entry per octopus merge awaiting its
  EDGE data — far under 128 KiB in practice. Commits are never cached.
- **Fast**: ≥ 300 MB/s including trailer checksum verification
  (measured ~450 MB/s on a commodity core, `cargo test --release`).
- **Strict**: unknown chunk ids are rejected, never skipped; duplicated
  chunk ids are consumed but ignored so they cannot overwrite confirmed
  data; parent positions are range-checked, so a file with the right commit
  count but misaligned parent links still fails; the trailer checksum is
  verified.
- **Deferred output**: octopus extra parents live in the EDGE chunk after
  CDAT, so they are emitted as `Event::ExtraParent` after all
  `Event::Commit` events instead of being buffered.

## Usage

```rust
use commit_graph_stream::{Event, Parser};

let mut parser = Parser::new();
let mut events: Vec<Event> = Vec::new();
for slice in file_bytes.chunks(4096) {   // any split points work
    parser.feed(slice, &mut events)?;
}
parser.finish(&mut events)?;             // detects truncation
```

Every `Error` carries the absolute file offset of the corruption.
`Event` covers the header, table-of-contents entries, fanout buckets,
commit ids (OIDL), commit records (CDAT: tree, parents, generation,
commit time), octopus extra parents (EDGE) and the verified trailer.
Bloom filter chunks (BIDX/BDAT) are length-validated and skipped.

## Tests

```
cargo test            # correctness, all chunkings, corruption offsets
cargo test --release  # also enforces the 300 MB/s throughput bound
```
