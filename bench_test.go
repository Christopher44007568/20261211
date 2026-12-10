package hclstream_test

import (
	"fmt"
	"testing"

	"github.com/feedback/hclstream"
)

func generateWorkload(blocks int) []byte {
	var builder []byte
	builder = make([]byte, 0, blocks*520)
	for i := 0; i < blocks; i++ {
		builder = append(builder, fmt.Sprintf("resource \"type_%d\" \"name_%d\" {\n", i%64, i)...)
		builder = append(builder, fmt.Sprintf("  id = %d\n", i)...)
		builder = append(builder, fmt.Sprintf("  label = \"value-%d\"\n", i)...)
		builder = append(builder, "  enabled = true\n"...)
		builder = append(builder, "  ports = [80, 443, 8080]\n"...)
		builder = append(builder, fmt.Sprintf("  tags = { Name = \"tag-%d\", Zone = \"zone-%d\" }\n", i, i%8)...)
		builder = append(builder, fmt.Sprintf("  doc = <<-EOT\n    hello ${var.name_%d} count ${index(items, %d)}\n    literal ) ( { }\nEOT\n", i, i)...)
		builder = append(builder, fmt.Sprintf("  items = [\n    { name = \"a-%d\", value = %d },\n    { name = \"b-%d\", value = %d }\n  ]\n", i, i, i, i+1)...)
		builder = append(builder, "}\n"...)
	}
	return builder
}

func BenchmarkParseGenerated(b *testing.B) {
	data := generateWorkload(20_000)
	b.SetBytes(int64(len(data)))
	b.ReportMetric(float64(len(data))/1e6, "MB")
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		file, err := hclstream.Parse(data)
		if err != nil {
			b.Fatalf("generated workload parse failed: %v", err)
		}
		if len(file.Body.Items) == 0 {
			b.Fatal("empty tree")
		}
	}
}

func TestGeneratedWorkloadChunkParityAndScale(t *testing.T) {
	data := generateWorkload(2_000)
	bulk, err := hclstream.Parse(data)
	if err != nil {
		t.Fatalf("bulk generated parse: %v", err)
	}
	for _, chunks := range [][][]byte{
		byteChunks(string(data)),
		randomChunks(string(data), 20261211),
		patternedChunks(string(data)),
	} {
		chunked, err := hclstream.ParseChunks(chunks)
		if err != nil {
			t.Fatalf("chunked generated parse: %v", err)
		}
		if canonicalJSON(t, chunked) != canonicalJSON(t, bulk) {
			t.Fatal("generated chunk tree differs")
		}
	}
}
