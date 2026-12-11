package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"time"

	"pagescan/internal/compact"
	"pagescan/internal/parquet"
)

const version = "1.0.0"

func main() {
	if len(os.Args) < 2 {
		usage()
		os.Exit(2)
	}

	var err error
	switch os.Args[1] {
	case "scan":
		err = runScan(os.Args[2:])
	case "stream":
		err = runStream(os.Args[2:])
	case "bench":
		err = runBench(os.Args[2:])
	case "version", "--version", "-version":
		fmt.Println("pagescan", version)
	case "-h", "--help", "help":
		usage()
	default:
		fmt.Fprintf(os.Stderr, "unknown command %q\n", os.Args[1])
		usage()
		os.Exit(2)
	}
	if err != nil {
		fmt.Fprintf(os.Stderr, "pagescan: %v\n", err)
		os.Exit(1)
	}
}

func usage() {
	fmt.Fprint(os.Stderr, `Usage:
  pagescan scan <parquet-file> [--format json|jsonl] [--buffer-kb 32] [--compact]
  pagescan stream <raw-page-stream> [--start-offset 0] [--codec 0] [--buffer-kb 32]
  pagescan bench [--bytes-mb 256] [--page-kb 64] [--buffer-kb 32] [--gate-mib-s 0]
  pagescan version
`)
}

func writeJSON(value any, indent bool) error {
	encoder := json.NewEncoder(os.Stdout)
	if indent {
		encoder.SetIndent("", "  ")
	}
	return encoder.Encode(value)
}

func bufferSizeFromKB(kb int) int {
	if kb <= 0 {
		return compact.DefaultBufferSize
	}
	return kb * 1024
}

// parseInterspersed lets command-line flags appear after positional paths while
// keeping the standard library flag parser for values and diagnostics.
func parseInterspersed(flags *flag.FlagSet, args []string) ([]string, error) {
	flagArgs := make([]string, 0, len(args))
	positionals := make([]string, 0, len(args))

	for i := 0; i < len(args); i++ {
		arg := args[i]
		if arg == "--" {
			positionals = append(positionals, args[i+1:]...)
			break
		}
		if !strings.HasPrefix(arg, "-") || arg == "-" {
			positionals = append(positionals, arg)
			continue
		}

		flagArgs = append(flagArgs, arg)
		name := strings.TrimLeft(arg, "-")
		if equals := strings.IndexByte(name, '='); equals >= 0 {
			name = name[:equals]
		}
		if !strings.Contains(arg, "=") {
			if flag := flags.Lookup(name); flag != nil {
				boolFlag, isBool := flag.Value.(interface{ IsBoolFlag() bool })
				if !isBool || !boolFlag.IsBoolFlag() {
					if i+1 >= len(args) {
						return nil, fmt.Errorf("flag -%s requires a value", name)
					}
					i++
					flagArgs = append(flagArgs, args[i])
				}
			}
		}
	}
	if err := flags.Parse(flagArgs); err != nil {
		return nil, err
	}
	return positionals, nil
}

func runScan(args []string) error {
	flags := flag.NewFlagSet("scan", flag.ContinueOnError)
	flags.SetOutput(os.Stderr)
	bufferKB := flags.Int("buffer-kb", 32, "fixed streaming buffer in KiB")
	compactOutput := flags.Bool("compact", false, "emit compact JSON")
	outputFormat := flags.String("format", "json", "output format: json or jsonl")
	positionals, err := parseInterspersed(flags, args)
	if err != nil {
		return err
	}
	if len(positionals) != 1 {
		return fmt.Errorf("scan requires exactly one Parquet file path")
	}
	if *outputFormat != "json" && *outputFormat != "jsonl" {
		return fmt.Errorf("invalid --format %q: want json or jsonl", *outputFormat)
	}

	if *outputFormat == "jsonl" {
		encoder := json.NewEncoder(os.Stdout)
		encoder.SetEscapeHTML(false)
		report, scanErr := parquet.ScanFile(positionals[0], parquet.FileOptions{
			BufferSize: bufferSizeFromKB(*bufferKB),
			Stream:     true,
			OnPage: func(page parquet.Page) error {
				return encoder.Encode(page)
			},
		})
		if report != nil {
			_ = encoder.Encode(map[string]any{
				"type":          "summary",
				"ok":            report.OK,
				"file_size":     report.FileSize,
				"footer_offset": report.FooterOffset,
				"footer_length": report.FooterLength,
				"metrics":       report.Metrics,
				"columns":       report.Columns,
				"errors":        report.Errors,
				"warnings":      report.Warnings,
			})
		}
		if scanErr != nil {
			return scanErr
		}
		if report == nil || !report.OK {
			return fmt.Errorf("scan validation failed")
		}
		return nil
	}

	report, err := parquet.ScanFile(positionals[0], parquet.FileOptions{
		BufferSize: bufferSizeFromKB(*bufferKB),
	})
	if report != nil {
		if writeErr := writeJSON(report, !*compactOutput); writeErr != nil {
			return writeErr
		}
	}
	if err != nil {
		return err
	}
	if !report.OK {
		return fmt.Errorf("scan validation failed with %d error(s)", len(report.Errors))
	}
	return nil
}

type streamReport struct {
	StartOffset int64               `json:"start_offset"`
	Codec       int32               `json:"compression_code"`
	Pages       []parquet.Page      `json:"pages"`
	Metrics     parquet.ScanMetrics `json:"metrics"`
	OK          bool                `json:"ok"`
	Errors      []string            `json:"errors,omitempty"`
}

func runStream(args []string) error {
	flags := flag.NewFlagSet("stream", flag.ContinueOnError)
	flags.SetOutput(os.Stderr)
	startOffset := flags.Int64("start-offset", 0, "absolute offset of byte zero in the stream")
	codecCode := flags.Int("codec", int(parquet.CodecUncompressed), "column compression codec code")
	bufferKB := flags.Int("buffer-kb", 32, "fixed streaming buffer in KiB")
	compactOutput := flags.Bool("compact", false, "emit compact JSON")
	positionals, err := parseInterspersed(flags, args)
	if err != nil {
		return err
	}
	if len(positionals) != 1 {
		return fmt.Errorf("stream requires exactly one raw page-stream file path")
	}

	file, err := os.Open(positionals[0])
	if err != nil {
		return err
	}
	defer file.Close()
	stat, err := file.Stat()
	if err != nil {
		return err
	}
	sectionLength := stat.Size() - *startOffset
	if sectionLength < 0 {
		return fmt.Errorf("start offset %d is beyond file size %d", *startOffset, stat.Size())
	}
	reader := io.NewSectionReader(file, *startOffset, sectionLength)
	codec := parquet.Codec(*codecCode)
	pages, metrics, scanErr := parquet.ScanReader(reader, parquet.ScanOptions{
		StartOffset: *startOffset,
		Codec:       codec,
		CodecKnown:  codec.Known(),
		BufferSize:  bufferSizeFromKB(*bufferKB),
	})

	report := streamReport{
		StartOffset: *startOffset,
		Codec:       int32(*codecCode),
		Pages:       pages,
		Metrics:     metrics,
		OK:          scanErr == nil,
	}
	if scanErr != nil {
		report.Errors = []string{scanErr.Error()}
	}
	if err := writeJSON(report, !*compactOutput); err != nil {
		return err
	}
	if scanErr != nil {
		return scanErr
	}
	return nil
}

type benchReport struct {
	Bytes          int64    `json:"bytes"`
	Pages          int      `json:"pages"`
	ElapsedSeconds float64  `json:"elapsed_seconds"`
	MiBPerSecond   float64  `json:"mib_per_second"`
	BufferBytes    int      `json:"buffer_bytes"`
	OK             bool     `json:"ok"`
	GateMiBPerSec  float64  `json:"gate_mib_per_second,omitempty"`
	GatePassed     bool     `json:"gate_passed,omitempty"`
	FixturePath    string   `json:"fixture_path"`
	Errors         []string `json:"errors,omitempty"`
}

func runBench(args []string) error {
	flags := flag.NewFlagSet("bench", flag.ContinueOnError)
	flags.SetOutput(os.Stderr)
	sizeMB := flags.Int("bytes-mb", 256, "logical page-body bytes in the generated fixture")
	pageKB := flags.Int("page-kb", 64, "body size per page in KiB")
	bufferKB := flags.Int("buffer-kb", 32, "fixed scanner buffer in KiB")
	gate := flags.Float64("gate-mib-s", 0, "optional throughput gate in MiB/s")
	keepFixture := flags.Bool("keep-fixture", false, "retain the generated benchmark file")
	if err := flags.Parse(args); err != nil {
		return err
	}
	if *sizeMB <= 0 || *pageKB <= 0 {
		return fmt.Errorf("bytes-mb and page-kb must be positive")
	}

	pageBodySize := int32(*pageKB * 1024)
	totalBytes := int64(*sizeMB) * 1024 * 1024
	pageCount := int((totalBytes + int64(pageBodySize) - 1) / int64(pageBodySize))
	pages := make([]parquet.FixturePage, 0, pageCount)
	for i := 0; i < pageCount; i++ {
		bodySize := pageBodySize
		remaining := totalBytes - int64(i)*int64(pageBodySize)
		if remaining < int64(pageBodySize) {
			bodySize = int32(remaining)
		}
		pages = append(pages, parquet.FixturePage{
			Type:      parquet.PageTypeData,
			Encoding:  parquet.EncodingPlain,
			NumValues: 1024,
			BodySize:  bodySize,
		})
	}

	temp, err := os.CreateTemp("", "pagescan-bench-*.parquet")
	if err != nil {
		return err
	}
	fixturePath := temp.Name()
	if !*keepFixture {
		defer os.Remove(fixturePath)
	}
	_, err = parquet.BuildParquet(temp, parquet.FixtureOptions{
		FileVersion: 1,
		Columns: []parquet.FixtureColumn{{
			Path:  []string{"bench"},
			Codec: parquet.CodecUncompressed,
			Pages: pages,
		}},
	})
	closeErr := temp.Close()
	if err != nil {
		return err
	}
	if closeErr != nil {
		return closeErr
	}

	start := time.Now()
	report, scanErr := parquet.ScanFile(fixturePath, parquet.FileOptions{
		BufferSize: bufferSizeFromKB(*bufferKB),
	})
	elapsed := time.Since(start).Seconds()

	scannedBytes := int64(0)
	pageTotal := 0
	if report != nil {
		scannedBytes = report.Metrics.BytesConsumed
		pageTotal = report.Metrics.Pages
	}
	if scannedBytes == 0 {
		scannedBytes = totalBytes
	}
	throughput := float64(scannedBytes) / (1024 * 1024) / elapsed
	benchReport := benchReport{
		Bytes:          scannedBytes,
		Pages:          pageTotal,
		ElapsedSeconds: elapsed,
		MiBPerSecond:   throughput,
		BufferBytes:    bufferSizeFromKB(*bufferKB),
		OK:             scanErr == nil && report != nil && report.OK,
		GateMiBPerSec:  *gate,
		FixturePath:    fixturePath,
	}
	if *gate > 0 {
		benchReport.GatePassed = throughput >= *gate
	}
	if report != nil && len(report.Errors) > 0 {
		benchReport.Errors = report.Errors
	}
	if scanErr != nil {
		benchReport.Errors = append(benchReport.Errors, scanErr.Error())
	}
	if err := writeJSON(benchReport, true); err != nil {
		return err
	}
	if scanErr != nil {
		return scanErr
	}
	if report == nil || !report.OK {
		return fmt.Errorf("benchmark scan validation failed")
	}
	if *gate > 0 && !benchReport.GatePassed {
		return fmt.Errorf("throughput %.1f MiB/s below gate %.1f", throughput, *gate)
	}
	if *keepFixture {
		fmt.Fprintf(os.Stderr, "fixture retained at %s (%s)\n", fixturePath, filepath.Base(fixturePath))
	}
	return nil
}
