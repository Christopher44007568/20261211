package dwarfline_test

import (
	"bytes"
	"testing"

	dwarfline "dwarfline"
)

func BenchmarkParseGeneratedBytes(b *testing.B) {
	data := dwarfline.GenerateLineWorkload(1, 1_000_000)
	b.SetBytes(int64(len(data)))
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		report := dwarfline.ParseBytes(data)
		if report.Error != nil {
			b.Fatal(report.Error)
		}
	}
}

func BenchmarkParseGeneratedReader(b *testing.B) {
	data := dwarfline.GenerateLineWorkload(1, 1_000_000)
	b.SetBytes(int64(len(data)))
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		report, err := dwarfline.ParseReader(bytes.NewReader(data))
		if err != nil || report.Error != nil {
			b.Fatalf("err=%v report=%+v", err, report.Error)
		}
	}
}

func TestThroughputGate(t *testing.T) {
	data := dwarfline.GenerateLineWorkload(1, 1_000_000)
	report := dwarfline.ParseBytes(data)
	if report.Error != nil {
		t.Fatal(report.Error)
	}
	if len(report.Records) != 1_000_001 {
		t.Fatalf("records=%d", len(report.Records))
	}
}
