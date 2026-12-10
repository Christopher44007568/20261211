package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"runtime"
	"time"

	"github.com/feedback/promqlparse/promql"
)

var workload = []string{
	"up",
	`http_requests_total{job="api", code=~"2.."}`,
	"rate(http_requests_total{job=\"api\"}[5m])",
	"sum by (job) (rate(http_requests_total[5m]))",
	"topk(3, quantile(0.9, rate(http_requests_total{code!=\"200\"}[10m])))",
	`label_replace(up{job="api"}, "instance", "$1", "instance", "([^:]+).*")`,
	"up offset 1h @ 1700000000",
	"rate(up[5m:1m]) + on(job) group_left(role) kube_pod_info",
}

var sink promql.Node

type report struct {
	Queries               int     `json:"queries"`
	ElapsedMilliseconds   float64 `json:"elapsed_ms"`
	QueriesPerSecond      float64 `json:"queries_per_second"`
	TotalAllocatedBytes   uint64  `json:"total_allocated_bytes"`
	AverageAllocatedBytes float64 `json:"average_allocated_bytes_per_query"`
	HeapAllocBytes        uint64  `json:"heap_alloc_bytes_after"`
	GateQPS               float64 `json:"gate_qps"`
	MaxAllocBytes         int     `json:"max_allocated_bytes_per_query"`
	QPSPassed             bool    `json:"qps_passed"`
	MemoryPassed          bool    `json:"memory_passed"`
	Passed                bool    `json:"passed"`
}

func main() {
	queries := flag.Int("queries", 100000, "number of parsed queries in the timed run")
	warmup := flag.Int("warmup", 1000, "number of warmup parses")
	gateQPS := flag.Float64("gate-qps", 100000, "minimum throughput in queries per second")
	maxAlloc := flag.Int("max-alloc-bytes", 64*1024, "maximum average allocated bytes per query")
	flag.Parse()

	for i := 0; i < *warmup; i++ {
		result, err := promql.Parse(workload[i%len(workload)])
		if err != nil {
			fmt.Fprintf(os.Stderr, "warmup parse failed: %v\n", err)
			os.Exit(2)
		}
		sink = result.AST
	}
	runtime.GC()

	var before runtime.MemStats
	var after runtime.MemStats
	runtime.ReadMemStats(&before)
	start := time.Now()
	for i := 0; i < *queries; i++ {
		result, err := promql.Parse(workload[i%len(workload)])
		if err != nil {
			fmt.Fprintf(os.Stderr, "benchmark parse failed for %q: %v\n", workload[i%len(workload)], err)
			os.Exit(2)
		}
		sink = result.AST
	}
	elapsed := time.Since(start)
	runtime.ReadMemStats(&after)

	totalAllocated := after.TotalAlloc - before.TotalAlloc
	avgAllocated := float64(totalAllocated) / float64(*queries)
	qps := float64(*queries) / elapsed.Seconds()
	rep := report{
		Queries:               *queries,
		ElapsedMilliseconds:   float64(elapsed.Microseconds()) / 1000,
		QueriesPerSecond:      qps,
		TotalAllocatedBytes:   totalAllocated,
		AverageAllocatedBytes: avgAllocated,
		HeapAllocBytes:        after.HeapAlloc,
		GateQPS:               *gateQPS,
		MaxAllocBytes:         *maxAlloc,
		QPSPassed:             qps >= *gateQPS,
		MemoryPassed:          avgAllocated <= float64(*maxAlloc),
	}
	rep.Passed = rep.QPSPassed && rep.MemoryPassed

	encoder := json.NewEncoder(os.Stdout)
	encoder.SetIndent("", "  ")
	if err := encoder.Encode(rep); err != nil {
		fmt.Fprintf(os.Stderr, "encode report: %v\n", err)
		os.Exit(1)
	}
	if !rep.Passed {
		os.Exit(1)
	}
}
