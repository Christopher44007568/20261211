package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"

	"machoslice"
)

func main() {
	os.Exit(run(os.Args[1:], os.Stdout, os.Stderr))
}

func run(args []string, stdout io.Writer, stderr io.Writer) int {
	if len(args) == 0 {
		printUsage(stderr)
		return 2
	}

	switch args[0] {
	case "parse":
		return runParse(args[1:], stdout, stderr)
	case "bench":
		return runBench(args[1:], stdout, stderr)
	case "help", "-h", "--help":
		printUsage(stdout)
		return 0
	default:
		fmt.Fprintf(stderr, "unknown command %q\n\n", args[0])
		printUsage(stderr)
		return 2
	}
}

func printUsage(w io.Writer) {
	fmt.Fprint(w, `Usage:
  machoslice parse [flags] <file>
  machoslice bench [flags]

Commands:
  parse   Parse a thin Mach-O or universal/fat Mach-O container.
  bench   Generate a deterministic workload and measure streaming throughput.

Parse flags:
  --chunk-size N   Feed the file in N-byte shards (default 65536; 0 reads all).
  --format json    Output JSON (default) or text.
  --strict         Exit non-zero when report.first_error is present.

Bench flags:
  --size N         Workload size in bytes (default 268435456).
  --chunk-size N   Streaming shard size (default 65536).
  --runs N         Timed runs (default 5).
  --mode MODE      file for disk read plus parse (default) or memory for Feed only.
  --output PATH    Write JSON report (default artifacts/benchmark-report.json).
`)
}

func runParse(args []string, stdout io.Writer, stderr io.Writer) int {
	flags := flag.NewFlagSet("parse", flag.ContinueOnError)
	flags.SetOutput(stderr)
	chunkSize := flags.Int("chunk-size", 64*1024, "chunk size in bytes; 0 reads the whole file")
	format := flags.String("format", "json", "output format: json or text")
	strict := flags.Bool("strict", false, "return exit code 1 when first_error is set")
	if err := flags.Parse(args); err != nil {
		return 2
	}
	if flags.NArg() != 1 {
		fmt.Fprintln(stderr, "parse requires exactly one file path")
		return 2
	}
	path := flags.Arg(0)

	var report *machoslice.Report
	if *chunkSize == 0 {
		data, err := os.ReadFile(path)
		if err != nil {
			fmt.Fprintf(stderr, "read %s: %v\n", path, err)
			return 1
		}
		report = machoslice.Parse(data)
	} else {
		file, err := os.Open(path)
		if err != nil {
			fmt.Fprintf(stderr, "open %s: %v\n", path, err)
			return 1
		}
		report, err = machoslice.ParseReader(file, *chunkSize)
		file.Close()
		if err != nil {
			fmt.Fprintf(stderr, "stream %s: %v\n", path, err)
			return 1
		}
	}

	switch *format {
	case "json":
		payload, err := machoslice.MarshalJSONReport(report)
		if err != nil {
			fmt.Fprintf(stderr, "encode report: %v\n", err)
			return 1
		}
		fmt.Fprintln(stdout, string(payload))
	case "text":
		writeTextReport(stdout, report)
	default:
		fmt.Fprintf(stderr, "unsupported format %q\n", *format)
		return 2
	}

	if *strict && report.FirstError != nil {
		return 1
	}
	return 0
}

func runBench(args []string, stdout io.Writer, stderr io.Writer) int {
	flags := flag.NewFlagSet("bench", flag.ContinueOnError)
	flags.SetOutput(stderr)
	size := flags.Int64("size", 256*1024*1024, "workload size in bytes")
	chunkSize := flags.Int("chunk-size", 64*1024, "streaming chunk size in bytes")
	runs := flags.Int("runs", 5, "number of timed runs")
	mode := flags.String("mode", "file", "benchmark mode: file (disk read plus parse) or memory (chunk feed only)")
	output := flags.String("output", filepath.Join("artifacts", "benchmark-report.json"), "JSON report output path")
	if err := flags.Parse(args); err != nil {
		return 2
	}
	if *size <= 0 || *chunkSize <= 0 || *runs <= 0 {
		fmt.Fprintln(stderr, "size, chunk-size, and runs must be positive")
		return 2
	}

	data := machoslice.GenerateWorkload(*size)
	var report *machoslice.BenchmarkReport
	var benchErr error
	switch *mode {
	case "memory":
		report = machoslice.BenchmarkStream(data, *chunkSize, *runs)
	case "file":
		temp, err := os.CreateTemp("", "machoslice-bench-*.macho")
		if err != nil {
			fmt.Fprintf(stderr, "create benchmark fixture: %v\n", err)
			return 1
		}
		tempPath := temp.Name()
		if _, err := temp.Write(data); err != nil {
			temp.Close()
			os.Remove(tempPath)
			fmt.Fprintf(stderr, "write benchmark fixture: %v\n", err)
			return 1
		}
		if err := temp.Close(); err != nil {
			os.Remove(tempPath)
			fmt.Fprintf(stderr, "close benchmark fixture: %v\n", err)
			return 1
		}
		report, benchErr = machoslice.BenchmarkFile(tempPath, *chunkSize, *runs)
		os.Remove(tempPath)
		if benchErr != nil {
			fmt.Fprintf(stderr, "benchmark file: %v\n", benchErr)
			return 1
		}
	default:
		fmt.Fprintf(stderr, "unsupported benchmark mode %q\n", *mode)
		return 2
	}
	if *output != "" {
		if err := os.MkdirAll(filepath.Dir(*output), 0o755); err != nil {
			fmt.Fprintf(stderr, "create report directory: %v\n", err)
			return 1
		}
		if err := machoslice.WriteBenchmarkReport(*output, report); err != nil {
			fmt.Fprintf(stderr, "write report: %v\n", err)
			return 1
		}
	}

	payload, _ := json.MarshalIndent(report, "", "  ")
	fmt.Fprintln(stdout, string(payload))
	if !report.Passed {
		return 1
	}
	return 0
}

func writeTextReport(w io.Writer, report *machoslice.Report) {
	fmt.Fprintf(w, "container: %s\n", report.Container)
	if report.ByteOrder != "" {
		fmt.Fprintf(w, "byte_order: %s\n", report.ByteOrder)
	}
	fmt.Fprintf(w, "input_size: %d\n", report.InputSize)
	fmt.Fprintf(w, "architectures: %s\n", joinNames(report.ArchitectureOrder))
	for _, slice := range report.Slices {
		fmt.Fprintf(w, "slice #%d %s cpu=0x%08x subtype=0x%08x bits=%d range=[%d,%d) size=%d table_offset=%d alignment=%d bounds=%t status=%s overlaps=%v\n",
			slice.Index, slice.Name, slice.CpuType, slice.CpuSubtype, slice.Bits,
			slice.Offset, slice.End, slice.Size, slice.TableOffset, slice.Alignment,
			slice.InBounds, slice.Status, slice.Overlaps,
		)
	}
	for _, overlap := range report.Overlaps {
		fmt.Fprintf(w, "overlap %d<->%d [%d,%d) bytes=%d relation=%s\n",
			overlap.A, overlap.B, overlap.Start, overlap.End, overlap.Bytes, overlap.Relation)
	}
	if report.FirstError != nil {
		fmt.Fprintf(w, "first_error: %+v\n", *report.FirstError)
	}
}

func joinNames(names []string) string {
	if len(names) == 0 {
		return "(none)"
	}
	result := names[0]
	for _, name := range names[1:] {
		result += ", " + name
	}
	return result
}
