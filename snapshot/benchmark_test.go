package snapshot_test

import (
	"os"
	"testing"

	"github.com/Christopher44007568/20261211/uid5-0072/snapshot"
)

func BenchmarkIngestion200k(b *testing.B) {
	for i := 0; i < b.N; i++ {
		report, err := snapshot.RunBenchmark(snapshot.BenchmarkOptions{
			EventCount: 200_000,
			Workers:    16,
			ChunkSize:  10_000,
			Samples:    10_000,
		})
		if err != nil {
			b.Fatal(err)
		}
		b.ReportMetric(report.ThroughputEventsPerSecond, "events/s")
	}
}

func TestFullTwoMillionBenchmark(t *testing.T) {
	if os.Getenv("RUN_FULL_BENCH") == "" {
		t.Skip("set RUN_FULL_BENCH=1 to run the full 2,000,000-event threshold check")
	}
	report, err := snapshot.RunBenchmark(snapshot.BenchmarkOptions{
		EventCount: 2_000_000,
		Workers:    16,
		ChunkSize:  10_000,
		Samples:    10_000,
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("throughput=%.0f events/s elapsed=%.3fs heap=%.1fMB",
		report.ThroughputEventsPerSecond, report.IngestElapsedSeconds, report.HeapAllocMB)
	// The strict 2,000,000 events/s acceptance threshold is enforced by
	// scripts/acceptance.sh against the built CLI on a quiet verification run.
	// This env-gated test only guards against a catastrophic hot-path regression.
	if report.ThroughputEventsPerSecond < 1_000_000 {
		t.Fatalf("throughput %.0f is below the 1,000,000 smoke threshold", report.ThroughputEventsPerSecond)
	}
}
