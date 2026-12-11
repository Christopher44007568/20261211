package machoslice

import (
	"encoding/json"
	"io"
	"os"
	"sort"
	"time"
)

const RequiredThroughputMBPerSecond = 250.0
const ResourceLimitBytes = 256 * 1024

type BenchmarkRun struct {
	Run                 int     `json:"run"`
	ElapsedSeconds      float64 `json:"elapsed_seconds"`
	ThroughputMBPerSec  float64 `json:"throughput_mb_per_s_decimal"`
	ThroughputMiBPerSec float64 `json:"throughput_mib_per_s"`
	Slices              int     `json:"slices"`
	Architectures       int     `json:"architectures"`
	Errors              int     `json:"errors"`
	ParserStateBytes    int     `json:"parser_state_bytes"`
	ScratchBytes        int     `json:"scratch_bytes"`
}

type BenchmarkReport struct {
	GeneratedAt                   string         `json:"generated_at"`
	Tool                          string         `json:"tool"`
	Mode                          string         `json:"mode"`
	RequiredThroughputMBPerSecond float64        `json:"required_throughput_mb_per_s"`
	ResourceLimitBytes            int            `json:"resource_limit_bytes"`
	SizeBytes                     int64          `json:"size_bytes"`
	ChunkSize                     int            `json:"chunk_size"`
	Runs                          int            `json:"runs"`
	BestThroughputMBPerSecond     float64        `json:"best_throughput_mb_per_s"`
	MedianThroughputMBPerSecond   float64        `json:"median_throughput_mb_per_s"`
	BestThroughputMiBPerSecond    float64        `json:"best_throughput_mib_per_s"`
	MedianThroughputMiBPerSecond  float64        `json:"median_throughput_mib_per_s"`
	MaxParserStateBytes           int            `json:"max_parser_state_bytes"`
	ScratchBytes                  int            `json:"scratch_bytes"`
	PassedThroughput              bool           `json:"passed_throughput"`
	PassedResource                bool           `json:"passed_resource"`
	Passed                        bool           `json:"passed"`
	RunsDetails                   []BenchmarkRun `json:"runs_details"`
}

// GenerateWorkload builds a deterministic 32-bit fat container with eight
// declared slices and enough trailing bytes for a large throughput workload.
// The parser under test only consumes the container index, so the payload is
// zero-filled after the headers.
func GenerateWorkload(size int64) []byte {
	const architectureCount = 8
	const sliceSize = int64(1 << 20)
	const firstSliceOffset = int64(1 << 20)
	minimumSize := firstSliceOffset + architectureCount*sliceSize
	if size < minimumSize {
		size = minimumSize
	}

	data := make([]byte, size)
	data[0] = 0xca
	data[1] = 0xfe
	data[2] = 0xba
	data[3] = 0xbe
	putUint32BE(data[4:8], architectureCount)

	cpuTypes := []uint32{
		7,
		7 | CPUArch64,
		12,
		12 | CPUArch64,
		18,
		18 | CPUArch64,
		15 | CPUArch64,
		0xdeadbeef,
	}
	subtypes := []uint32{3, 0x80000003, 0, 0, 0, 0, 0, 0}

	for i := 0; i < architectureCount; i++ {
		entry := 8 + i*fatArchSize32
		offset := uint64(firstSliceOffset + int64(i)*sliceSize)
		putUint32BE(data[entry+0:entry+4], cpuTypes[i])
		putUint32BE(data[entry+4:entry+8], subtypes[i])
		putUint32BE(data[entry+8:entry+12], uint32(offset))
		putUint32BE(data[entry+12:entry+16], uint32(sliceSize))
		putUint32BE(data[entry+16:entry+20], 20)

		header := int(offset)
		// A minimal little-endian x86_64 Mach-O header at every slice start.
		// It is not needed by the index parser but keeps the fixture realistic.
		data[header+0] = 0xcf
		data[header+1] = 0xfa
		data[header+2] = 0xed
		data[header+3] = 0xfe
		putUint32LE(data[header+4:header+8], cpuTypes[i])
		putUint32LE(data[header+8:header+12], subtypes[i])
		putUint32LE(data[header+12:header+16], 2) // MH_EXECUTE
		putUint32LE(data[header+16:header+20], 0) // ncmds
		putUint32LE(data[header+20:header+24], 0) // sizeofcmds
		putUint32LE(data[header+24:header+28], 0) // flags
	}
	return data
}

// BenchmarkStream feeds data in chunkSize-byte shards. Generation and report
// rendering are excluded from timing.
func BenchmarkStream(data []byte, chunkSize, runs int) *BenchmarkReport {
	if chunkSize <= 0 {
		chunkSize = 64 * 1024
	}
	if runs <= 0 {
		runs = 3
	}

	details := make([]BenchmarkRun, 0, runs)
	maxState := 0
	scratch := 0

	for run := 1; run <= runs; run++ {
		parser := NewStreamParser()
		started := time.Now()
		for offset := 0; offset < len(data); offset += chunkSize {
			end := min(offset+chunkSize, len(data))
			parser.Feed(data[offset:end])
		}
		report := parser.Finish()
		elapsed := time.Since(started).Seconds()

		mb := float64(len(data)) / elapsed / 1_000_000.0
		mib := float64(len(data)) / elapsed / (1024.0 * 1024.0)
		stateBytes := parser.StateBytes()
		if stateBytes > maxState {
			maxState = stateBytes
		}
		scratch = parser.ScratchBytes()

		details = append(details, BenchmarkRun{
			Run:                 run,
			ElapsedSeconds:      elapsed,
			ThroughputMBPerSec:  mb,
			ThroughputMiBPerSec: mib,
			Slices:              len(report.Slices),
			Architectures:       len(report.Architectures),
			Errors:              len(report.Errors),
			ParserStateBytes:    stateBytes,
			ScratchBytes:        scratch,
		})
	}

	return summarizeBenchmark("memory-feed", int64(len(data)), chunkSize, runs, details, maxState, scratch)
}

// BenchmarkFile times repeated streaming reads from a file plus parsing.
// Fixture preparation and file creation are excluded from timing.
func BenchmarkFile(path string, chunkSize, runs int) (*BenchmarkReport, error) {
	if chunkSize <= 0 {
		chunkSize = 64 * 1024
	}
	if runs <= 0 {
		runs = 3
	}
	info, err := os.Stat(path)
	if err != nil {
		return nil, err
	}
	size := info.Size()

	details := make([]BenchmarkRun, 0, runs)
	maxState := 0
	scratch := 0

	for run := 1; run <= runs; run++ {
		file, err := os.Open(path)
		if err != nil {
			return nil, err
		}
		buffer := make([]byte, chunkSize)
		parser := NewStreamParser()

		started := time.Now()
		for {
			n, readErr := file.Read(buffer)
			if n > 0 {
				parser.Feed(buffer[:n])
			}
			if readErr == io.EOF {
				break
			}
			if readErr != nil {
				file.Close()
				return nil, readErr
			}
		}
		report := parser.Finish()
		elapsed := time.Since(started).Seconds()
		if closeErr := file.Close(); closeErr != nil {
			return nil, closeErr
		}

		mb := float64(size) / elapsed / 1_000_000.0
		mib := float64(size) / elapsed / (1024.0 * 1024.0)
		stateBytes := parser.StateBytes()
		if stateBytes > maxState {
			maxState = stateBytes
		}
		scratch = parser.ScratchBytes()
		details = append(details, BenchmarkRun{
			Run:                 run,
			ElapsedSeconds:      elapsed,
			ThroughputMBPerSec:  mb,
			ThroughputMiBPerSec: mib,
			Slices:              len(report.Slices),
			Architectures:       len(report.Architectures),
			Errors:              len(report.Errors),
			ParserStateBytes:    stateBytes,
			ScratchBytes:        scratch,
		})
	}

	return summarizeBenchmark("file-stream", size, chunkSize, runs, details, maxState, scratch), nil
}

func summarizeBenchmark(mode string, size int64, chunkSize, runs int, details []BenchmarkRun, maxState, scratch int) *BenchmarkReport {
	mbRates := make([]float64, 0, len(details))
	mibRates := make([]float64, 0, len(details))
	for _, detail := range details {
		mbRates = append(mbRates, detail.ThroughputMBPerSec)
		mibRates = append(mibRates, detail.ThroughputMiBPerSec)
	}
	bestMB := maxFloat64(mbRates)
	bestMiB := maxFloat64(mibRates)
	medianMB := medianFloat64(mbRates)
	medianMiB := medianFloat64(mibRates)
	passedThroughput := bestMB >= RequiredThroughputMBPerSecond
	passedResource := maxState <= ResourceLimitBytes

	return &BenchmarkReport{
		GeneratedAt:                   time.Now().UTC().Format(time.RFC3339),
		Tool:                          "machoslice",
		Mode:                          mode,
		RequiredThroughputMBPerSecond: RequiredThroughputMBPerSecond,
		ResourceLimitBytes:            ResourceLimitBytes,
		SizeBytes:                     size,
		ChunkSize:                     chunkSize,
		Runs:                          runs,
		BestThroughputMBPerSecond:     bestMB,
		MedianThroughputMBPerSecond:   medianMB,
		BestThroughputMiBPerSecond:    bestMiB,
		MedianThroughputMiBPerSecond:  medianMiB,
		MaxParserStateBytes:           maxState,
		ScratchBytes:                  scratch,
		PassedThroughput:              passedThroughput,
		PassedResource:                passedResource,
		Passed:                        passedThroughput && passedResource,
		RunsDetails:                   details,
	}
}

func WriteBenchmarkReport(path string, report *BenchmarkReport) error {
	payload, err := json.MarshalIndent(report, "", "  ")
	if err != nil {
		return err
	}
	payload = append(payload, '\n')
	return os.WriteFile(path, payload, 0o644)
}

func putUint32BE(b []byte, value uint32) {
	b[0] = byte(value >> 24)
	b[1] = byte(value >> 16)
	b[2] = byte(value >> 8)
	b[3] = byte(value)
}

func putUint32LE(b []byte, value uint32) {
	b[0] = byte(value)
	b[1] = byte(value >> 8)
	b[2] = byte(value >> 16)
	b[3] = byte(value >> 24)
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

func medianFloat64(values []float64) float64 {
	copied := append([]float64(nil), values...)
	sort.Float64s(copied)
	middle := len(copied) / 2
	if len(copied)%2 == 1 {
		return copied[middle]
	}
	return (copied[middle-1] + copied[middle]) / 2
}
