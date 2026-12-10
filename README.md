# elfnote — streaming ELF note & core-segment parser

Parses `SHT_NOTE` sections and `PT_NOTE` segments (including core files)
from ELF32/ELF64 binaries in either byte order, without loading the file
into memory.

## Build & test

```
make            # builds elfnote-dump
make test       # synthetic ELF corpus vs. full-read reference parser
make bench      # throughput check (needs >= 600 MB/s)
```

## Usage

```
./elfnote-dump <elf-file>     # dump every note: offset, type, name, desc
./elfnote-dump --count <f>    # parse only, print note count (benchmarking)
```

Dump format per note (name/desc are hex, emitted in chunks for long
payloads — concatenate consecutive `name `/`desc ` lines):

```
note offset=<file-offset> type=<u32> namesz=<n> descsz=<n>
name <hex>
desc <hex>
end
```

Warnings (truncated tables, size conflicts, truncated notes) go to stderr.

## Design

- **Streaming**: a single 32 KiB buffer (`elfnote.c`) is refilled with
  `pread`; note names/descriptors are delivered to the caller in bounded
  chunks via callbacks, so temporary memory stays far below 1 MB even for
  multi-megabyte descriptors. The whole file is never loaded.
- **Reporting granularity**: a note is reported only after its 12-byte
  header (namesz/descsz/type) is fully read; truncated trailing notes are
  dropped with a warning, never half-reported.
- **Alignment**: name/desc padding is computed relative to the note-region
  start (as ELF writers emit it) and padding bytes are skipped regardless
  of content, so misaligned or garbage filler cannot desync later entries.
- **No merging**: every note is emitted individually — entries sharing a
  name but differing in type stay separate.
- **Conflicts are honored**: section/segment ranges that extend past EOF
  are clamped with a warning (never silently ignored); truncated section
  or program header tables stop the walk gracefully.
- **Extended numbering**: `e_shnum == 0`, `e_phnum == PN_XNUM` and
  `SHN_XINDEX` are resolved via section header 0.

## Files

- `elfnote.h` / `elfnote.c` — parser library (callback API)
- `main.c` — `elfnote-dump` CLI
- `tests/elfutil.py` — ELF assembler + independent full-read reference
- `tests/run_tests.py` — correctness corpus (endianness, alignment, long
  descs, duplicate names, truncated tables, size conflicts)
- `tests/bench.py` — throughput benchmark
