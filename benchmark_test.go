package machoslice_test

import (
	"testing"

	"machoslice"
)

func TestBenchmarkStreamMeetsGate(t *testing.T) {
	data := machoslice.GenerateWorkload(16 << 20)
	report := machoslice.BenchmarkStream(data, 64*1024, 3)
	if !report.PassedThroughput {
		t.Fatalf("throughput best=%.2f MB/s median=%.2f MB/s limit=%.0f",
			report.BestThroughputMBPerSecond, report.MedianThroughputMBPerSecond,
			machoslice.RequiredThroughputMBPerSecond)
	}
	if !report.PassedResource || report.MaxParserStateBytes > machoslice.ResourceLimitBytes {
		t.Fatalf("parser state=%d bytes limit=%d", report.MaxParserStateBytes, machoslice.ResourceLimitBytes)
	}
	if report.RunsDetails[0].Slices != 8 || report.RunsDetails[0].Architectures != 8 || report.RunsDetails[0].Errors != 0 {
		t.Fatalf("unexpected workload counts: %+v", report.RunsDetails[0])
	}
}

func BenchmarkStream64MiB(b *testing.B) {
	data := machoslice.GenerateWorkload(64 << 20)
	chunkSize := 64 * 1024
	b.SetBytes(int64(len(data)))
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		parser := machoslice.NewStreamParser()
		for offset := 0; offset < len(data); offset += chunkSize {
			end := min(offset+chunkSize, len(data))
			parser.Feed(data[offset:end])
		}
		report := parser.Finish()
		if len(report.Slices) != 8 || report.FirstError != nil {
			b.Fatalf("unexpected report slices=%d first=%v", len(report.Slices), report.FirstError)
		}
	}
}
