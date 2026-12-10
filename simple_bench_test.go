package hclstream_test

import (
	"fmt"
	"os"
	"testing"
	"time"

	"github.com/feedback/hclstream"
)

func generateSimpleWorkload(blocks int) []byte {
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

func BenchmarkParseSimpleBlocks(b *testing.B) {
	data := generateSimpleWorkload(100_000)
	b.SetBytes(int64(len(data)))
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		file, err := hclstream.Parse(data)
		if err != nil {
			b.Fatal(err)
		}
		if len(file.Body.Items) != 100_000 {
			b.Fatalf("unexpected blocks %d", len(file.Body.Items))
		}
	}
}

func TestSimpleWorkloadPerformanceReport(t *testing.T) {
	if os.Getenv("HCLSTREAM_ACCEPTANCE") == "" {
		t.Skip("performance report requires HCLSTREAM_ACCEPTANCE=1")
	}
	data := generateSimpleWorkload(100_000)
	for round := 0; round < 3; round++ {
		start := time.Now()
		file, err := hclstream.Parse(data)
		elapsed := time.Since(start)
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("simple round %d: %.1f MB/s blocks=%d", round+1, float64(len(data))/elapsed.Seconds()/1e6, len(file.Body.Items))
	}
}
