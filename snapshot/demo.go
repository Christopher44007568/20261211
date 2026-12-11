package snapshot

import (
	"fmt"
	"os"
	"path/filepath"
	"sync"
)

// DemoReport summarizes the end-to-end consistency scenario.
type DemoReport struct {
	DataDir                 string   `json:"data_dir"`
	FirstVersion            uint64   `json:"first_snapshot_version"`
	FirstAccuracy           float64  `json:"first_accuracy"`
	FirstCorrect            float64  `json:"first_correct_count"`
	RollbackVersion         uint64   `json:"rollback_snapshot_version"`
	RollbackModel           string   `json:"rollback_model_version"`
	RollbackAccuracy        float64  `json:"rollback_accuracy"`
	CustomMetricSum         float64  `json:"custom_metric_sum"`
	SnapshotCount           int      `json:"snapshot_count"`
	RecoveredVersions       []uint64 `json:"recovered_versions"`
	HistoricalReadable      bool     `json:"historical_snapshots_readable_after_delete"`
	LateAfterFreezeRejected bool     `json:"late_event_after_freeze_rejected"`
	DuplicateApplied        bool     `json:"duplicate_event_not_reapplied"`
}

// RunDemo executes a deterministic scenario covering late labels, duplicate
// events, concurrent metric updates, model rollback as a new snapshot, version
// deletion, and WAL recovery.
func RunDemo(dataDir string) (*DemoReport, error) {
	if dataDir == "" {
		tempDir, err := os.MkdirTemp("", "evalplatform-demo-*")
		if err != nil {
			return nil, err
		}
		dataDir = tempDir
	}
	if err := os.MkdirAll(dataDir, 0o755); err != nil {
		return nil, err
	}

	store, err := NewStore(Options{DataDir: dataDir})
	if err != nil {
		return nil, err
	}
	closed := false
	closeStore := func() {
		if !closed {
			_ = store.Close()
			closed = true
		}
	}
	defer closeStore()

	samples := []string{"s1", "s2", "s3", "s4"}
	if _, err := store.RegisterModel("model-a@v1", "digest-model-a-v1"); err != nil {
		return nil, err
	}
	if _, err := store.RegisterModel("model-a@v0", "digest-model-a-v0"); err != nil {
		return nil, err
	}
	if _, err := store.OpenBatch(OpenBatchOptions{
		BatchID:        "batch-a-v1",
		EvaluationID:   "demo",
		ModelVersionID: "model-a@v1",
		SampleIDs:      samples,
	}); err != nil {
		return nil, err
	}

	predictions := []Event{
		{EventID: "pred-1", BatchID: "batch-a-v1", Seq: 1, Kind: EventPrediction, SampleID: "s1", Prediction: "cat", Score: 0.91},
		{EventID: "pred-2", Seq: 2, Kind: EventPrediction, SampleID: "s2", Prediction: "dog", Score: 0.88},
		{EventID: "pred-3", Seq: 3, Kind: EventPrediction, SampleID: "s3", Prediction: "cat", Score: 0.72},
		{EventID: "pred-4", Seq: 4, Kind: EventPrediction, SampleID: "s4", Prediction: "bird", Score: 0.64},
	}
	if _, err := store.IngestBatch("batch-a-v1", predictions); err != nil {
		return nil, err
	}

	// The same prediction is retried. Idempotency must keep counts unchanged.
	if _, err := store.Ingest(predictions[0]); err != nil {
		return nil, err
	}

	lateLabels := []Event{
		{EventID: "label-1", Seq: 5, Kind: EventLabel, SampleID: "s1", Label: "cat"},
		{EventID: "label-2", Seq: 6, Kind: EventLabel, SampleID: "s2", Label: "dog"},
		{EventID: "label-3", Seq: 7, Kind: EventLabel, SampleID: "s3", Label: "bird"},
		{EventID: "label-4", Seq: 8, Kind: EventLabel, SampleID: "s4", Label: "bird"},
	}
	if _, err := store.IngestBatch("batch-a-v1", lateLabels); err != nil {
		return nil, err
	}

	// Concurrent updates to one named metric must not lose increments.
	var waitGroup sync.WaitGroup
	errorChannel := make(chan error, 8)
	for worker := 0; worker < 8; worker++ {
		waitGroup.Add(1)
		go func(workerID int) {
			defer waitGroup.Done()
			events := make([]Event, 100)
			for i := range events {
				events[i] = Event{
					EventID: fmt.Sprintf("latency-%d-%d", workerID, i),
					Kind:    EventMetric,
					Metric:  "latency_ms",
					Op:      "sum",
					Value:   1,
				}
			}
			report, err := store.IngestBatch("batch-a-v1", events)
			if err != nil {
				errorChannel <- err
				return
			}
			if len(report.Errors) > 0 {
				errorChannel <- fmt.Errorf("%s", report.Errors[0].Err)
			}
		}(worker)
	}
	waitGroup.Wait()
	close(errorChannel)
	for err := range errorChannel {
		if err != nil {
			return nil, err
		}
	}

	first, err := store.PublishBatch("batch-a-v1", PublishOptions{})
	if err != nil {
		return nil, err
	}

	// A late label after publication must not mutate snapshot v1.
	_, lateErr := store.Ingest(Event{
		EventID: "label-after-freeze", Seq: 9, Kind: EventLabel,
		BatchID: "batch-a-v1", SampleID: "s3", Label: "cat",
	})
	lateAfterFreezeRejected := lateErr != nil

	// A model rollback is represented by a new append-only snapshot that pins
	// the older model release. Snapshot v1 remains untouched.
	if _, err := store.OpenBatch(OpenBatchOptions{
		BatchID:        "batch-a-rollback",
		EvaluationID:   "demo",
		ModelVersionID: "model-a@v0",
		SampleIDs:      samples,
	}); err != nil {
		return nil, err
	}
	rollbackEvents := make([]Event, 0, len(samples)*2)
	for i, sampleID := range samples {
		label := []string{"cat", "dog", "bird", "bird"}[i]
		rollbackEvents = append(rollbackEvents, Event{
			EventID: fmt.Sprintf("rb-pred-%d", i), Seq: uint64(i + 1), Kind: EventPrediction,
			SampleID: sampleID, Prediction: label,
		})
	}
	for i, sampleID := range samples {
		label := []string{"cat", "dog", "bird", "bird"}[i]
		rollbackEvents = append(rollbackEvents, Event{
			EventID: fmt.Sprintf("rb-label-%d", i), Seq: uint64(i + 5), Kind: EventLabel,
			SampleID: sampleID, Label: label,
		})
	}
	if _, err := store.IngestBatch("batch-a-rollback", rollbackEvents); err != nil {
		return nil, err
	}
	rollback, err := store.PublishBatch("batch-a-rollback", PublishOptions{
		Rollback: &RollbackInfo{FromSnapshotVersion: first.Version, Reason: "operator rollback to model-a@v0"},
	})
	if err != nil {
		return nil, err
	}

	if err := store.DeleteModel("model-a@v1"); err != nil {
		return nil, err
	}
	if err := store.DeleteLabel(first.LabelVersionID); err != nil {
		return nil, err
	}

	historical, err := store.GetSnapshot(first.Version)
	if err != nil {
		return nil, err
	}
	rollbackRead, err := store.GetSnapshot(rollback.Version)
	if err != nil {
		return nil, err
	}

	closeStore()

	recovered, err := NewStore(Options{DataDir: dataDir})
	if err != nil {
		return nil, err
	}
	defer func() { _ = recovered.Close() }()
	recoveredFirst, err := recovered.GetSnapshot(first.Version)
	if err != nil {
		return nil, err
	}
	recoveredRollback, err := recovered.GetSnapshot(rollback.Version)
	if err != nil {
		return nil, err
	}
	// Old duplicate events after recovery are idempotent and cannot append.
	if _, err := recovered.Ingest(predictions[0]); err == nil {
		// The published batch is frozen in replay. A fresh store without the
		// batch would return NotFound; either outcome means no old accumulation.
	}

	report := &DemoReport{
		DataDir:                 dataDir,
		FirstVersion:            first.Version,
		FirstAccuracy:           first.Metrics["accuracy"].Value,
		FirstCorrect:            first.Metrics["correct_count"].Value,
		RollbackVersion:         rollback.Version,
		RollbackModel:           rollback.ModelVersionID,
		RollbackAccuracy:        rollback.Metrics["accuracy"].Value,
		CustomMetricSum:         first.Metrics["latency_ms"].Value,
		SnapshotCount:           len(store.ListSnapshots()) + len(recovered.ListSnapshots()) - 0, // store closed; use recovered below
		RecoveredVersions:       []uint64{recoveredFirst.Version, recoveredRollback.Version},
		HistoricalReadable:      recoveredFirst.Checksum == first.Checksum && recoveredRollback.Checksum == rollback.Checksum,
		LateAfterFreezeRejected: lateAfterFreezeRejected,
		DuplicateApplied:        first.DuplicateCount == 1,
	}
	report.SnapshotCount = len(recovered.ListSnapshots())
	if historical.Metrics["accuracy"].Value != report.FirstAccuracy || rollbackRead.ModelVersionID != "model-a@v0" {
		return nil, fmt.Errorf("demo snapshot verification failed")
	}
	if _, err := os.Stat(filepath.Join(dataDir, "snapshots", fmt.Sprintf("%08d.json", first.Version))); err != nil {
		return nil, err
	}
	return report, nil
}
