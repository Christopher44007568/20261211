package main

import (
	"bytes"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"runtime"
	"strconv"
	"time"
	"unsafe"

	dwarfline "dwarfline"
)

type runResult struct {
	Run             int     `json:"run"`
	DurationSeconds float64 `json:"duration_seconds"`
	ThroughputMBps  float64 `json:"throughput_mib_per_second"`
	Records         int     `json:"records"`
	Error           string  `json:"error,omitempty"`
}

type benchmarkReport struct {
	UID                    string      `json:"uid"`
	InputPath              string      `json:"input_path,omitempty"`
	Generated              bool        `json:"generated"`
	UnitCount              int         `json:"unit_count"`
	RecordsPerUnit         int         `json:"records_per_unit"`
	InputBytes             int64       `json:"input_bytes"`
	RecordCount            int         `json:"record_count"`
	UnitCountParsed        int         `json:"unit_count_parsed"`
	Runs                   []runResult `json:"runs"`
	MedianThroughputMBps   float64     `json:"median_throughput_mib_per_second"`
	BestThroughputMBps     float64     `json:"best_throughput_mib_per_second"`
	ThroughputPassed       bool        `json:"throughput_passed"`
	ThroughputGateMBps     float64     `json:"throughput_gate_mib_per_second"`
	GateStat               string      `json:"gate_stat"`
	RSSBytes               uint64      `json:"rss_bytes"`
	HeapAllocBytes         uint64      `json:"heap_alloc_bytes"`
	RecordTableBytes       uint64      `json:"record_table_bytes"`
	AuxiliaryEstimateBytes uint64      `json:"auxiliary_estimate_bytes"`
	AuxiliaryRatio         float64     `json:"auxiliary_ratio"`
	MemoryPassed           bool        `json:"memory_passed"`
	MemoryGateRatio        float64     `json:"memory_gate_ratio"`
	Status                 string      `json:"status"`
}

func main() {
	if err := run(os.Args[1:]); err != nil {
		fmt.Fprintln(os.Stderr, "dwarflinebench:", err)
		os.Exit(1)
	}
}

func run(args []string) error {
	flags := flag.NewFlagSet("dwarflinebench", flag.ContinueOnError)
	flags.SetOutput(os.Stderr)
	path := flags.String("path", "", "parse an existing raw DWARF stream or ELF file instead of generating workload")
	units := flags.Int("units", 2, "generated compilation units")
	recordsPerUnit := flags.Int("records", 1_000_000, "generated ordinary rows per unit")
	runs := flags.Int("runs", 5, "timed parse runs")
	out := flags.String("out", "artifacts/dwarfline-benchmark.json", "write JSON report")
	throughputGate := flags.Float64("throughput-gate", 80, "minimum throughput MiB/s")
	memoryGate := flags.Float64("memory-gate-ratio", 1.2, "maximum auxiliary/record-table ratio")
	gateStat := flags.String("gate-stat", "median", "statistic used for the throughput gate: median or best")
	if err := flags.Parse(args); err != nil {
		return err
	}
	if *runs < 1 {
		return fmt.Errorf("runs must be at least 1")
	}

	var input []byte
	report := benchmarkReport{
		UID:                "5-0028",
		InputPath:          *path,
		UnitCount:          *units,
		RecordsPerUnit:     *recordsPerUnit,
		ThroughputGateMBps: *throughputGate,
		MemoryGateRatio:    *memoryGate,
		Runs:               make([]runResult, 0, *runs),
	}

	if *path != "" {
		info, err := os.Stat(*path)
		if err != nil {
			return err
		}
		report.InputBytes = info.Size()
	} else {
		report.Generated = true
		input = dwarfline.GenerateLineWorkload(*units, *recordsPerUnit)
		report.InputBytes = int64(len(input))
	}

	var finalReport *dwarfline.Report
	warmupReport, warmupErr := parseBenchmarkInput(*path, input)
	if warmupErr != nil {
		return warmupErr
	}
	if warmupReport != nil && warmupReport.Error != nil {
		return fmt.Errorf("warmup parse first error: %s", warmupReport.Error)
	}
	warmupReport = nil
	runtime.GC()
	for runIndex := 0; runIndex < *runs; runIndex++ {
		runtime.GC()
		start := time.Now()
		parsed, parseErr := parseBenchmarkInput(*path, input)
		elapsed := time.Since(start)
		if parseErr != nil {
			return fmt.Errorf("run %d parse failed: %w", runIndex+1, parseErr)
		}
		if parsed.Error != nil {
			return fmt.Errorf("run %d first parse error: %s", runIndex+1, parsed.Error)
		}
		duration := elapsed.Seconds()
		result := runResult{
			Run:             runIndex + 1,
			DurationSeconds: duration,
			ThroughputMBps:  float64(report.InputBytes) / duration / (1024 * 1024),
			Records:         len(parsed.Records),
		}
		report.Runs = append(report.Runs, result)
		report.RecordCount = len(parsed.Records)
		report.UnitCountParsed = len(parsed.Units)
		if runIndex == *runs-1 {
			finalReport = parsed
		}
		fmt.Fprintf(os.Stderr, "run %d: %.3f s, %.1f MiB/s, %d records\n",
			result.Run, duration, result.ThroughputMBps, result.Records)
	}

	throughputs := make([]float64, len(report.Runs))
	for i, result := range report.Runs {
		throughputs[i] = result.ThroughputMBps
	}
	report.MedianThroughputMBps = medianFloat64(throughputs)
	report.BestThroughputMBps = maxFloat64(throughputs)
	report.GateStat = *gateStat
	gateThroughput := report.MedianThroughputMBps
	if *gateStat == "best" {
		gateThroughput = report.BestThroughputMBps
	}
	if *gateStat != "median" && *gateStat != "best" {
		return fmt.Errorf("invalid gate-stat %q: must be median or best", *gateStat)
	}
	report.ThroughputPassed = gateThroughput >= *throughputGate

	runtime.GC()
	var memoryStats runtime.MemStats
	runtime.ReadMemStats(&memoryStats)
	report.HeapAllocBytes = memoryStats.HeapAlloc
	report.RSSBytes = readRSSBytes()
	report.RecordTableBytes = estimateRecordTableBytes(finalReport)
	if report.HeapAllocBytes > report.RecordTableBytes {
		report.AuxiliaryEstimateBytes = report.HeapAllocBytes - report.RecordTableBytes
	}
	if report.RecordTableBytes > 0 {
		report.AuxiliaryRatio = float64(report.AuxiliaryEstimateBytes) / float64(report.RecordTableBytes)
	}
	report.MemoryPassed = report.AuxiliaryRatio <= *memoryGate

	if report.ThroughputPassed && report.MemoryPassed {
		report.Status = "passed"
	} else {
		report.Status = "failed"
	}

	if err := os.MkdirAll("artifacts", 0o755); err != nil {
		return err
	}
	encoded, err := json.MarshalIndent(report, "", "  ")
	if err != nil {
		return err
	}
	if err := os.WriteFile(*out, append(encoded, '\n'), 0o644); err != nil {
		return err
	}
	fmt.Println(string(encoded))
	if report.Status != "passed" {
		return fmt.Errorf("performance gate failed: throughput %s %.1f MiB/s gate %.1f; median %.1f best %.1f; auxiliary ratio %.3f gate %.2f",
			*gateStat, gateThroughput, *throughputGate, report.MedianThroughputMBps, report.BestThroughputMBps,
			report.AuxiliaryRatio, *memoryGate)
	}
	return nil
}

func estimateRecordTableBytes(report *dwarfline.Report) uint64 {
	if report == nil {
		return 0
	}
	return uint64(cap(report.Records)) * uint64(unsafe.Sizeof(dwarfline.Record{}))
}

func parseBenchmarkInput(path string, input []byte) (*dwarfline.Report, error) {
	if path != "" {
		return dwarfline.ParseFile(path)
	}
	return dwarfline.ParseReader(bytes.NewReader(input))
}

func readRSSBytes() uint64 {
	data, err := os.ReadFile("/proc/self/status")
	if err != nil {
		return 0
	}
	for _, line := range bytes.Split(data, []byte("\n")) {
		if !bytes.HasPrefix(line, []byte("VmRSS:")) {
			continue
		}
		fields := bytes.Fields(line)
		if len(fields) < 2 {
			return 0
		}
		value, err := strconv.ParseUint(string(fields[1]), 10, 64)
		if err != nil {
			return 0
		}
		return value * 1024
	}
	return 0
}

func medianFloat64(values []float64) float64 {
	sorted := append([]float64(nil), values...)
	for i := 0; i < len(sorted); i++ {
		for j := i + 1; j < len(sorted); j++ {
			if sorted[j] < sorted[i] {
				sorted[i], sorted[j] = sorted[j], sorted[i]
			}
		}
	}
	if len(sorted)%2 == 1 {
		return sorted[len(sorted)/2]
	}
	return (sorted[len(sorted)-1] + sorted[len(sorted)/2]) / 2
}

func maxFloat64(values []float64) float64 {
	best := values[0]
	for _, value := range values[1:] {
		if value > best {
			best = value
		}
	}
	return best
}
