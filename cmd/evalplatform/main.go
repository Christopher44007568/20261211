package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"runtime"

	"github.com/Christopher44007568/20261211/uid5-0072/snapshot"
)

func main() {
	if len(os.Args) < 2 {
		usage()
		os.Exit(2)
	}

	var err error
	switch os.Args[1] {
	case "benchmark":
		err = runBenchmark(os.Args[2:])
	case "demo":
		err = runDemo(os.Args[2:])
	case "help", "-h", "--help":
		usage()
	default:
		fmt.Fprintf(os.Stderr, "unknown command: %s\n", os.Args[1])
		usage()
		os.Exit(2)
	}
	if err != nil {
		fmt.Fprintf(os.Stderr, "error: %v\n", err)
		os.Exit(1)
	}
}

func usage() {
	fmt.Println(`evalplatform - versioned metric snapshot platform

Usage:
  evalplatform benchmark [flags]
  evalplatform demo [flags]

Benchmark flags:
  --events int         Number of events to ingest (default 2000000)
  --workers int        Concurrent producer workers (default GOMAXPROCS)
  --chunk-size int     Events per batch call (default 10000)
  --samples int        Distinct sample identities (default 10000)
  --output string      Write JSON report to this file

Demo flags:
  --dir string         Durable store directory (default creates a temp directory)
  --output string      Write JSON report to this file`)
}

func runBenchmark(args []string) error {
	flags := flag.NewFlagSet("benchmark", flag.ContinueOnError)
	events := flags.Int("events", 2_000_000, "number of events")
	workers := flags.Int("workers", runtime.NumCPU(), "worker count")
	chunkSize := flags.Int("chunk-size", 10_000, "batch chunk size")
	samples := flags.Int("samples", 10_000, "distinct samples")
	output := flags.String("output", "", "report output path")
	if err := flags.Parse(args); err != nil {
		return err
	}

	report, err := snapshot.RunBenchmark(snapshot.BenchmarkOptions{
		EventCount: *events,
		Workers:    *workers,
		ChunkSize:  *chunkSize,
		Samples:    *samples,
	})
	if err != nil {
		return err
	}
	return writeReport(*output, report)
}

func runDemo(args []string) error {
	flags := flag.NewFlagSet("demo", flag.ContinueOnError)
	dir := flags.String("dir", "", "store directory")
	output := flags.String("output", "", "report output path")
	if err := flags.Parse(args); err != nil {
		return err
	}

	report, err := snapshot.RunDemo(*dir)
	if err != nil {
		return err
	}
	return writeReport(*output, report)
}

func writeReport(outputPath string, report any) error {
	data, err := json.MarshalIndent(report, "", "  ")
	if err != nil {
		return err
	}
	data = append(data, '\n')
	if outputPath == "" {
		_, err = os.Stdout.Write(data)
		return err
	}
	if err := os.MkdirAll(filepath.Dir(outputPath), 0o755); err != nil {
		return err
	}
	return os.WriteFile(outputPath, data, 0o644)
}
