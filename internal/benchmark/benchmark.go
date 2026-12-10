package benchmark

import (
	"encoding/json"
	"os"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"time"

	"measurementagreement/internal/agreement"
)

// Options controls the deterministic ingestion benchmark.
type Options struct {
	Pairs      int64   `json:"pairs"`
	Runs       int     `json:"runs"`
	Warmup     int     `json:"warmup"`
	Distinct   int64   `json:"distinct"`
	Seed       uint64  `json:"seed"`
	ReportPath string  `json:"report_path,omitempty"`
	GateRate   float64 `json:"gate_rate,omitempty"`
}

// RunResult is one measured ingestion run.
type RunResult struct {
	RunNumber           int     `json:"run_number"`
	Pairs               int64   `json:"pairs"`
	IngestSeconds       float64 `json:"ingest_seconds"`
	PairsPerSecond      float64 `json:"pairs_per_second"`
	ResultSeconds       float64 `json:"result_seconds"`
	StateRSSBytes       int64   `json:"state_rss_bytes"`
	StateHeapAllocBytes int64   `json:"state_heap_alloc_bytes"`
	PeakRSSBytes        int64   `json:"peak_rss_bytes"`
	ValidPairs          int     `json:"valid_pairs"`
	DistinctDifferences int     `json:"distinct_differences"`
	OutlierCount        int     `json:"outlier_count"`
}

// Report is the machine-readable benchmark result.
type Report struct {
	OK                        bool        `json:"ok"`
	ThroughputUnit            string      `json:"throughput_unit"`
	GatePairsPerSecond        float64     `json:"gate_pairs_per_second,omitempty"`
	Options                   Options     `json:"options"`
	Warmup                    []RunResult `json:"warmup_runs,omitempty"`
	Runs                      []RunResult `json:"runs"`
	MedianPairsPerSecond      float64     `json:"median_pairs_per_second"`
	BestPairsPerSecond        float64     `json:"best_pairs_per_second"`
	WorstPairsPerSecond       float64     `json:"worst_pairs_per_second"`
	MedianStateRSSBytes       int64       `json:"median_state_rss_bytes"`
	MedianStateHeapAllocBytes int64       `json:"median_state_heap_alloc_bytes"`
	MedianPeakRSSBytes        int64       `json:"median_peak_rss_bytes"`
}

// Run executes warmup and measured runs. The workload is generated in memory
// and exercises the public streaming AddPair entry point.
func Run(options Options) Report {
	if options.Pairs <= 0 {
		options.Pairs = 1_000_000
	}
	if options.Runs <= 0 {
		options.Runs = 3
	}
	if options.Warmup < 0 {
		options.Warmup = 0
	}
	if options.Distinct < 0 {
		options.Distinct = 0
	}
	if options.Seed == 0 {
		options.Seed = 50033
	}

	report := Report{
		OK:                 true,
		ThroughputUnit:     "pairs_per_second",
		GatePairsPerSecond: options.GateRate,
		Options:            options,
	}

	for i := 0; i < options.Warmup; i++ {
		report.Warmup = append(report.Warmup, executeRun(options, i+1))
	}
	for i := 0; i < options.Runs; i++ {
		report.Runs = append(report.Runs, executeRun(options, i+1))
	}

	rates := make([]float64, 0, len(report.Runs))
	stateRSS := make([]int64, 0, len(report.Runs))
	stateHeap := make([]int64, 0, len(report.Runs))
	peakRSS := make([]int64, 0, len(report.Runs))
	for _, result := range report.Runs {
		rates = append(rates, result.PairsPerSecond)
		stateRSS = append(stateRSS, result.StateRSSBytes)
		stateHeap = append(stateHeap, result.StateHeapAllocBytes)
		peakRSS = append(peakRSS, result.PeakRSSBytes)
	}
	sort.Float64s(rates)
	sort.Slice(stateRSS, func(i, j int) bool { return stateRSS[i] < stateRSS[j] })
	sort.Slice(stateHeap, func(i, j int) bool { return stateHeap[i] < stateHeap[j] })
	sort.Slice(peakRSS, func(i, j int) bool { return peakRSS[i] < peakRSS[j] })

	report.MedianPairsPerSecond = medianFloat(rates)
	report.BestPairsPerSecond = rates[len(rates)-1]
	report.WorstPairsPerSecond = rates[0]
	report.MedianStateRSSBytes = medianInt64(stateRSS)
	report.MedianStateHeapAllocBytes = medianInt64(stateHeap)
	report.MedianPeakRSSBytes = medianInt64(peakRSS)
	if options.GateRate > 0 && report.MedianPairsPerSecond < options.GateRate {
		report.OK = false
	}
	return report
}

// WriteJSON writes the report with stable indentation.
func (r Report) WriteJSON(path string) error {
	data, err := json.MarshalIndent(r, "", "  ")
	if err != nil {
		return err
	}
	data = append(data, '\n')
	if path == "" {
		_, err = os.Stdout.Write(data)
		return err
	}
	return os.WriteFile(path, data, 0o644)
}

func executeRun(options Options, runNumber int) RunResult {
	evaluator := agreement.NewEvaluator(agreement.DefaultConfig())
	rng := newSplitMix64(options.Seed + uint64(runNumber)*0x9e3779b97f4a7c15)

	start := time.Now()
	for i := int64(0); i < options.Pairs; i++ {
		randomBits := rng()
		a := float64(randomBits%10000) / 10.0

		var difference float64
		switch {
		case i == 0:
			difference = 1_000_000_000_000.0
		case i == options.Pairs-1:
			difference = -1_000_000_000_000.0
		case options.Distinct > 0:
			difference = float64(i % options.Distinct)
		default:
			difference = float64(i) + float64(randomBits%1000)/1000.0
		}
		b := a + difference

		if err := evaluator.AddPair(agreement.Pair{
			ID: strconv.FormatInt(i, 10),
			A:  a,
			B:  b,
		}); err != nil {
			panic(err)
		}
	}
	ingestSeconds := time.Since(start).Seconds()

	runtime.GC()
	var memory runtime.MemStats
	runtime.ReadMemStats(&memory)
	stateRSS := readRSSBytes()
	stateHeap := int64(memory.HeapAlloc)

	resultStart := time.Now()
	report := evaluator.Result()
	resultSeconds := time.Since(resultStart).Seconds()
	runtime.KeepAlive(evaluator)
	peakRSS := readRSSBytes()

	return RunResult{
		RunNumber:           runNumber,
		Pairs:               options.Pairs,
		IngestSeconds:       ingestSeconds,
		PairsPerSecond:      float64(options.Pairs) / ingestSeconds,
		ResultSeconds:       resultSeconds,
		StateRSSBytes:       stateRSS,
		StateHeapAllocBytes: stateHeap,
		PeakRSSBytes:        peakRSS,
		ValidPairs:          report.Counts.ValidPairs,
		DistinctDifferences: report.DistinctDifferences,
		OutlierCount:        report.OutlierCount,
	}
}

func newSplitMix64(seed uint64) func() uint64 {
	state := seed
	return func() uint64 {
		state += 0x9e3779b97f4a7c15
		z := state
		z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9
		z = (z ^ (z >> 27)) * 0x94d049bb133111eb
		return z ^ (z >> 31)
	}
}

func medianFloat(values []float64) float64 {
	if len(values) == 0 {
		return 0
	}
	middle := len(values) / 2
	if len(values)%2 == 1 {
		return values[middle]
	}
	return (values[middle-1] + values[middle]) / 2
}

func medianInt64(values []int64) int64 {
	if len(values) == 0 {
		return 0
	}
	middle := len(values) / 2
	if len(values)%2 == 1 {
		return values[middle]
	}
	return (values[middle-1] + values[middle]) / 2
}

func readRSSBytes() int64 {
	data, err := os.ReadFile("/proc/self/status")
	if err != nil {
		return 0
	}
	for _, line := range strings.Split(string(data), "\n") {
		if !strings.HasPrefix(line, "VmRSS:") {
			continue
		}
		fields := strings.Fields(line)
		if len(fields) < 2 {
			return 0
		}
		kib, err := strconv.ParseInt(fields[1], 10, 64)
		if err != nil {
			return 0
		}
		return kib * 1024
	}
	return 0
}
