# 20261211 — Streaming ASN.1 BER/CER event parser

A dependency-free C99 push parser for ASN.1 BER/CER streams. Feed bytes in
any chunking (down to one byte at a time); receive structural events with
absolute offsets and full tag paths through a callback.

## Guarantees

- **Chunking invariance** — identical event paths, raw values and error
  offsets for whole-buffer, byte-by-byte, or random-chunk feeding
  (verified by fuzz tests).
- **Bounded memory** — the parser is a fixed-size struct (38,312 bytes,
  < 64 KB per stream); no heap allocation, no value buffering.
- **Fast** — > 150 MB/s on small-object streams; bulk content bytes are
  handed to the callback without copying.
- **Strict structure** — nested constructed values, indefinite lengths,
  high-tag-number form, 64-bit lengths, unknown tags (parsed generically,
  never treated as plain bytes). Truncated headers/content and missing
  end-of-contents are reported at exact offsets; missing EOCs are never
  guessed.
- **Deep nesting** — up to `BER_MAX_DEPTH` (1024) levels with full path
  reporting; beyond that a recoverable `BER_ERR_DEPTH` event is emitted
  and the subtree is tracked silently (256 more levels), so objects after
  a deep container still parse correctly.

## Events

`ENTER` / `EXIT` (constructed), `LEAF_BEGIN` / `VALUE` / `LEAF_END`
(primitive; `VALUE` chunks concatenate to the raw content),
`ERROR` (with `BER_ERR_*` code and absolute offset). Every event carries
the full path from the outermost object to the current element. See
`include/ber_parser.h` for the field validity of each event type.

## Usage

```c
ber_parser p;
ber_parser_init(&p, my_callback, my_user, 0 /* or BER_OPT_CER */);
int rc = ber_parser_feed(&p, data, len);   /* repeat per chunk */
rc = ber_parser_finish(&p);                /* signal end of stream */
```

## Build & verify

```
make test    # unit + chunk-invariance + fuzz (13k+ checks)
make bench   # throughput benchmark
```
