package snapshot

import (
	"fmt"
	"runtime"
	"sync"
	"sync/atomic"
	"time"
)

// BenchmarkOptions controls the synthetic throughput workload.
type BenchmarkOptions struct {
	EventCount int
	Workers    int
	ChunkSize  int
	Samples    int
}

// BenchmarkReport is the machine-readable result of a throughput run.
type BenchmarkReport struct {
	EventCount                       int     `json:"event_count"`
	Workers                          int     `json:"workers"`
	ChunkSize                        int     `json:"chunk_size"`
	SampleCount                      int     `json:"sample_count"`
	IngestElapsedSeconds             float64 `json:"ingest_elapsed_seconds"`
	PublishElapsedSeconds            float64 `json:"publish_elapsed_seconds"`
	ThroughputEventsPerSecond        float64 `json:"throughput_events_per_second"`
	PublishThroughputEventsPerSecond float64 `json:"publish_throughput_events_per_second"`
	AppliedEvents                    int     `json:"applied_events"`
	DuplicateEvents                  int     `json:"duplicate_events"`
	SnapshotVersion                  uint64  `json:"snapshot_version"`
	Accuracy                         float64 `json:"accuracy"`
	HeapAllocMB                      float64 `json:"heap_alloc_mb"`
	Goroutines                       int     `json:"goroutines"`
	CPUs                             int     `json:"cpus"`
}

// RunBenchmark generates compact observation events and ingests them through
// the public concurrent batch API. Event construction is included in the
// timed ingestion interval, so the number is an end-to-end engine workload
// rather than a micro-benchmark of one map operation.
func RunBenchmark(options BenchmarkOptions) (*BenchmarkReport, error) {
	if options.EventCount <= 0 {
		options.EventCount = 2_000_000
	}
	if options.Workers <= 0 {
		options.Workers = runtime.NumCPU()
	}
	if options.ChunkSize <= 0 {
		options.ChunkSize = 10_000
	}
	if options.Samples <= 0 {
		options.Samples = 10_000
	}

	store, err := NewStore(Options{})
	if err != nil {
		return nil, err
	}
	modelID := "bench-model@v1"
	batchID := "bench-batch"
	sampleIDs := make([]string, options.Samples)
	for i := range sampleIDs {
		sampleIDs[i] = fmt.Sprintf("sample-%06d", i)
	}
	if _, err := store.RegisterModel(modelID, "bench-model-digest"); err != nil {
		return nil, err
	}
	if _, err := store.OpenBatch(OpenBatchOptions{
		BatchID:        batchID,
		EvaluationID:   "throughput",
		ModelVersionID: modelID,
		SampleIDs:      sampleIDs,
	}); err != nil {
		return nil, err
	}

	var nextEventID atomic.Uint64
	var applied atomic.Int64
	var duplicate atomic.Int64
	errorChannel := make(chan error, options.Workers)
	var waitGroup sync.WaitGroup

	started := time.Now()
	eventsPerWorker := options.EventCount / options.Workers
	remainder := options.EventCount % options.Workers
	for worker := 0; worker < options.Workers; worker++ {
		count := eventsPerWorker
		if worker < remainder {
			count++
		}
		waitGroup.Add(1)
		go func(workerID, count int) {
			defer waitGroup.Done()
			processed := 0
			for processed < count {
				chunkLength := options.ChunkSize
				if chunkLength > count-processed {
					chunkLength = count - processed
				}
				events := make([]Event, chunkLength)
				for i := range events {
					sequence := nextEventID.Add(1)
					sampleIndex := int(sequence % uint64(options.Samples))
					predictionClass := fmt.Sprintf("class-%d", sequence%3)
					labelClass := fmt.Sprintf("class-%d", (sequence+1)%3)
					events[i] = Event{
						EventID:    fmt.Sprintf("evt-%012d", sequence),
						Kind:       EventObservation,
						SampleID:   sampleIDs[sampleIndex],
						Prediction: predictionClass,
						Label:      labelClass,
						Score:      float64(sequence%1000) / 1000,
					}
				}
				report, err := store.IngestBatch(batchID, events)
				if err != nil {
					errorChannel <- fmt.Errorf("worker %d: %w", workerID, err)
					return
				}
				if len(report.Errors) > 0 {
					errorChannel <- fmt.Errorf("worker %d event %s: %s", workerID, report.Errors[0].EventID, report.Errors[0].Err)
					return
				}
				applied.Add(int64(report.Applied))
				duplicate.Add(int64(report.Duplicates))
				processed += chunkLength
			}
		}(worker, count)
	}
	waitGroup.Wait()
	close(errorChannel)
	for err := range errorChannel {
		if err != nil {
			return nil, err
		}
	}
	ingestElapsed := time.Since(started).Seconds()

	publishStart := time.Now()
	snapshot, err := store.PublishBatch(batchID, PublishOptions{})
	if err != nil {
		return nil, err
	}
	publishElapsed := time.Since(publishStart).Seconds()

	var memoryStats runtime.MemStats
	runtime.ReadMemStats(&memoryStats)
	accuracy := snapshot.Metrics["accuracy"].Value
	report := &BenchmarkReport{
		EventCount:                       options.EventCount,
		Workers:                          options.Workers,
		ChunkSize:                        options.ChunkSize,
		SampleCount:                      options.Samples,
		IngestElapsedSeconds:             ingestElapsed,
		PublishElapsedSeconds:            publishElapsed,
		ThroughputEventsPerSecond:        float64(options.EventCount) / ingestElapsed,
		PublishThroughputEventsPerSecond: float64(options.EventCount) / (ingestElapsed + publishElapsed),
		AppliedEvents:                    int(applied.Load()),
		DuplicateEvents:                  int(duplicate.Load()),
		SnapshotVersion:                  snapshot.Version,
		Accuracy:                         accuracy,
		HeapAllocMB:                      float64(memoryStats.HeapAlloc) / (1024 * 1024),
		Goroutines:                       runtime.NumGoroutine(),
		CPUs:                             runtime.NumCPU(),
	}
	return report, nil
}
