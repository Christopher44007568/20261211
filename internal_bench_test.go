package hclstream

import (
	"fmt"
	"testing"
	"time"
)

func benchmarkSplitterWorkload(blocks int) []byte {
	var data []byte
	for i := 0; i < blocks; i++ {
		data = append(data, fmt.Sprintf("resource \"aws_instance\" \"web-%d\" {\n", i)...)
		data = append(data, fmt.Sprintf("  id = %d\n", i)...)
		data = append(data, fmt.Sprintf("  name = \"web-%d\"\n", i)...)
		data = append(data, "  enabled = true\n"...)
		data = append(data, "  count = 3\n"...)
		data = append(data, "}\n"...)
	}
	return data
}

func BenchmarkItemSplitterOnly(b *testing.B) {
	data := benchmarkSplitterWorkload(100_000)
	b.SetBytes(int64(len(data)))
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		splitter := newItemSplitter(func(Item) error { return nil })
		if err := splitter.feed(data); err != nil {
			b.Fatal(err)
		}
		if err := splitter.finish(); err != nil {
			b.Fatal(err)
		}
	}
}

func TestStreamingBoundaryThroughputGate(t *testing.T) {
	if raceDetectorEnabled() {
		t.Skip("throughput threshold is not comparable under the race detector")
	}
	data := benchmarkSplitterWorkload(100_000)
	maxItem := 0
	splitter := newItemSplitter(func(item Item) error {
		if len(item.Data) > maxItem {
			maxItem = len(item.Data)
		}
		return nil
	})
	start := time.Now()
	if err := splitter.feed(data); err != nil {
		t.Fatal(err)
	}
	if err := splitter.finish(); err != nil {
		t.Fatal(err)
	}
	elapsed := time.Since(start)
	throughput := float64(len(data)) / elapsed.Seconds() / 1_000_000
	t.Logf("boundary scanner: %.1f MB/s on %.2f MB; largest complete item=%d bytes", throughput, float64(len(data))/1e6, maxItem)
	if throughput < 100 {
		t.Fatalf("boundary scanner throughput %.1f MB/s below 100 MB/s", throughput)
	}
	if maxItem > 4096 {
		t.Fatalf("current-item buffer grew to %d bytes for small repeated blocks", maxItem)
	}
}
