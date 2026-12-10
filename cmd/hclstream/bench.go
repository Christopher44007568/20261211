package main

import (
	"flag"
	"fmt"
	"os"
	"time"

	"github.com/feedback/hclstream"
)

type benchRound struct {
	Round         int     `json:"round"`
	ElapsedMS     float64 `json:"elapsedMs"`
	ThroughputMBs float64 `json:"throughputMBps"`
	RootBlocks    int     `json:"rootBlocks"`
}

type benchReport struct {
	Mode       string       `json:"mode"`
	Blocks     int          `json:"blocks"`
	Bytes      int          `json:"bytes"`
	ChunkSize  int          `json:"chunkSize"`
	Rounds     []benchRound `json:"rounds"`
	MinMBps    float64      `json:"minMBps"`
	MedianMBps float64      `json:"medianMBps"`
}

func benchCommand(args []string) int {
	flags := flag.NewFlagSet("bench", flag.ContinueOnError)
	blocks := flags.Int("blocks", 20_000, "number of generated resource blocks")
	rounds := flags.Int("rounds", 3, "timed parse rounds")
	chunkSize := flags.Int("chunk-size", 0, "feed through StreamParser in chunks; 0 uses direct Parse")
	if err := flags.Parse(args); err != nil {
		return 2
	}
	data := generateBenchmarkWorkload(*blocks)
	report := benchReport{Mode: "direct-parse", Blocks: *blocks, Bytes: len(data), ChunkSize: *chunkSize}
	if *chunkSize > 0 {
		report.Mode = "stream-feed"
	}

	var rates []float64
	for round := 1; round <= *rounds; round++ {
		start := time.Now()
		rootBlocks := 0
		var file *hclstream.File
		var err error
		if *chunkSize > 0 {
			parser := hclstream.NewStreamParser()
			for offset := 0; offset < len(data); offset += *chunkSize {
				end := min(offset+*chunkSize, len(data))
				if feedErr := parser.Feed(data[offset:end]); feedErr != nil {
					fmt.Fprintf(os.Stderr, "stream feed failed: %v\n", feedErr)
					return 1
				}
			}
			file, err = parser.Finish()
		} else {
			file, err = hclstream.Parse(data)
		}
		elapsed := time.Since(start)
		if err != nil {
			fmt.Fprintf(os.Stderr, "parse failed: %v\n", err)
			return 1
		}
		rootBlocks = len(file.Body.Items)
		rate := float64(len(data)) / elapsed.Seconds() / 1_000_000
		rates = append(rates, rate)
		report.Rounds = append(report.Rounds, benchRound{
			Round:         round,
			ElapsedMS:     float64(elapsed.Microseconds()) / 1000,
			ThroughputMBs: rate,
			RootBlocks:    rootBlocks,
		})
	}
	report.MinMBps = minFloat(rates)
	report.MedianMBps = medianFloat(rates)
	writeJSON(report)
	return 0
}

func minFloat(values []float64) float64 {
	if len(values) == 0 {
		return 0
	}
	result := values[0]
	for _, value := range values[1:] {
		if value < result {
			result = value
		}
	}
	return result
}

func medianFloat(values []float64) float64 {
	if len(values) == 0 {
		return 0
	}
	copied := append([]float64(nil), values...)
	for i := 0; i < len(copied); i++ {
		for j := i + 1; j < len(copied); j++ {
			if copied[j] < copied[i] {
				copied[i], copied[j] = copied[j], copied[i]
			}
		}
	}
	return copied[len(copied)/2]
}

func generateBenchmarkWorkload(blocks int) []byte {
	var data []byte
	for i := 0; i < blocks; i++ {
		data = append(data, fmt.Sprintf("resource \"type_%d\" \"name_%d\" {\n", i%64, i)...)
		data = append(data, fmt.Sprintf("  id = %d\n", i)...)
		data = append(data, fmt.Sprintf("  label = \"value-%d\"\n", i)...)
		data = append(data, "  enabled = true\n"...)
		data = append(data, "  ports = [80, 443, 8080]\n"...)
		data = append(data, fmt.Sprintf("  tags = { Name = \"tag-%d\", Zone = \"zone-%d\" }\n", i, i%8)...)
		data = append(data, fmt.Sprintf("  doc = <<-EOT\n    hello ${var.name_%d} count ${index(items, %d)}\n    literal ) ( { }\nEOT\n", i, i)...)
		data = append(data, fmt.Sprintf("  items = [\n    { name = \"a-%d\", value = %d },\n    { name = \"b-%d\", value = %d }\n  ]\n", i, i, i, i+1)...)
		data = append(data, "}\n"...)
	}
	return data
}
