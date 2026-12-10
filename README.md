# hclstream

`hclstream` is a dependency-free Go parser for the HCL native configuration
syntax. It is built for arbitrary byte chunking: one-byte feeds, small network
reads, and large burst chunks all drive the same lexical state machine and
recursive-descent grammar.

The parser returns a typed expression tree with global byte offsets,
one-based line numbers, byte columns, source ranges, and structured error
paths. It does not recover by guessing unknown syntax.

## Requirements coverage

- Labeled blocks and unlabeled blocks, including repeated block types and
  nested block hierarchy.
- Object constructors and lists of objects, including nested lists and
  objects.
- Heredocs (`<<MARKER` and indented `<<-MARKER`) with line-oriented
  terminator detection.
- Double-quoted templates and `${...}` interpolations. Interpolation
  expressions are parsed with their own absolute source ranges. Multiple
  interpolations in one heredoc remain separate tree nodes and positions.
- `#`, `//`, and `/* ... */` comments. Comment bytes do not affect block,
  string, heredoc, or bracket boundaries.
- Truncated lists, objects, calls, strings, heredocs, and blocks produce
  stable `ParseError` values across chunking modes.
- Parentheses and braces inside quoted templates or heredoc text are lexical
  content and cannot close an outer block early.
- Byte-by-byte and burst-chunk parsing produce deep-equal ASTs and errors.

The supported expression grammar includes literals, identifiers, unary and
binary operators, comparisons, logical operators, conditionals,
parentheses, lists, objects, function calls, attribute access, and indexing.

## Streaming API

```go
package main

import (
    "fmt"
    "os"

    "github.com/feedback/hclstream"
)

func main() {
    data, _ := os.ReadFile("config.hcl")
    file, err := hclstream.Parse(data)
    if err != nil {
        fmt.Fprintln(os.Stderr, err)
        os.Exit(1)
    }
    fmt.Println(file.Body.Items)
}
```

For an actual byte stream:

```go
parser := hclstream.NewStreamParser()
for {
    chunk := make([]byte, 32*1024)
    n, readErr := reader.Read(chunk)
    if n > 0 {
        if err := parser.Feed(chunk[:n]); err != nil {
            return err
        }
    }
    if readErr == io.EOF {
        break
    }
    if readErr != nil {
        return readErr
    }
}
file, err := parser.Finish()
```

`ParseChunks([][]byte)` and `ParseReader(io.Reader)` are convenience wrappers
around the same feeder.

The incremental boundary scanner retains only the current top-level item. A
complete block or attribute may be buffered until its boundary is reached, as
allowed by the streaming contract, but the feeder never concatenates the
entire input into one parser-owned document buffer.

## Positions and errors

`Position.Offset` is a zero-based byte offset. `Line` is one-based and
`Column` is a one-based byte column, so UTF-8 text and CRLF inputs remain
stable under arbitrary chunk boundaries. `Range` is half-open.

Parse errors implement `error` and expose `*hclstream.ParseError`:

```go
type ParseError struct {
    Kind     ErrorKind
    Message  string
    Range    Range
    Path     []PathSegment
    PathText string
}
```

`PathText` identifies the configuration container, for example
`resource "aws_s3_bucket" "example" > attribute "policy" > list index [1]`.
The same error kind, range, path, and message are produced by bulk and
chunked parsing.

`RenderTemplate` is a small optional helper for templates and heredocs. It
evaluates each `${...}` part through a caller-supplied resolver and wraps
resolver failures in `TemplateEvalError` with that interpolation's source
range. Repeated evaluation of one heredoc therefore keeps each interpolation
position distinct.

## Command line

Parse a file and print indented JSON:

```bash
go run ./cmd/hclstream parse testdata/rich.hcl
```

Print compact JSON:

```bash
go run ./cmd/hclstream parse --compact testdata/rich.hcl
```

Run the generated workload benchmark:

```bash
go run ./cmd/hclstream bench --blocks 20000 --rounds 3
go run ./cmd/hclstream bench --blocks 10000 --rounds 2 --chunk-size 1048576
```

## Tests

```bash
gofmt -w .
go vet ./...
go test ./... -count=1
go test -race ./... -count=1
bash run_all_tests.sh
```

The test suite includes a rich configuration with labeled blocks, nested
blocks, object lists, heredocs, interpolations, and all comment styles; bulk,
one-byte, patterned, deterministic random, and generated-workload chunk
comparisons; error parity and error-path checks; CRLF and UTF-8 parity; and
strict rejection of unknown structures. `TestStreamingBoundaryThroughputGate`
asserts that the incremental boundary scanner stays above 100 MB/s on the
repeated-block workload and keeps the current item bounded for small blocks.

The lexical boundary scanner has a dedicated benchmark:

```bash
go test -run '^$' -bench BenchmarkItemSplitterOnly -benchtime=1s
```

On the development WSL2/AMD Ryzen 7 9700X environment, that scanner processes
the 11 MB repeated-block workload at roughly 226-255 MB/s. End-to-end typed
tree throughput is allocation-bound because every configuration node and
source string is retained in the returned expression tree; the CLI benchmark
reports the actual median for the generated complex workload.

## Layout

- `position.go`, `errors.go`, `ast.go`: public position, error, and AST types.
- `splitter.go`: resumable lexical item-boundary scanner.
- `parser.go`, `expression.go`, `template_parser.go`, `matcher.go`,
  `template_text.go`: strict recursive-descent grammar and template handling.
- `stream.go`: chunk feeder and one-shot entry points.
- `cmd/hclstream`: JSON parser and benchmark CLI.
- `*_test.go`, `testdata/`: parity, correctness, race, and benchmark coverage.
