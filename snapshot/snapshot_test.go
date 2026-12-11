package snapshot_test

import (
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/Christopher44007568/20261211/uid5-0072/snapshot"
)

var fixedTime = time.Date(2026, 12, 11, 2, 3, 4, 0, time.UTC)

func newTestStore(t *testing.T) *snapshot.Store {
	t.Helper()
	store, err := snapshot.NewStore(snapshot.Options{})
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	t.Cleanup(func() { _ = store.Close() })
	return store
}

func registerModel(t *testing.T, store *snapshot.Store, id string) {
	t.Helper()
	if _, err := store.RegisterModel(id, "digest-"+id); err != nil {
		t.Fatalf("RegisterModel(%s): %v", id, err)
	}
}

func openBatch(t *testing.T, store *snapshot.Store, options snapshot.OpenBatchOptions) {
	t.Helper()
	if _, err := store.OpenBatch(options); err != nil {
		t.Fatalf("OpenBatch(%s): %v", options.BatchID, err)
	}
}

func requireNoReportErrors(t *testing.T, report *snapshot.BatchReport, err error) {
	t.Helper()
	if err != nil {
		t.Fatalf("IngestBatch returned error: %v", err)
	}
	if report == nil {
		t.Fatal("IngestBatch returned nil report")
	}
	if len(report.Errors) != 0 {
		t.Fatalf("IngestBatch errors: %+v", report.Errors)
	}
}

func metricValue(t *testing.T, snap *snapshot.Snapshot, name string) snapshot.MetricValue {
	t.Helper()
	value, ok := snap.Metrics[name]
	if !ok {
		names := make([]string, 0, len(snap.Metrics))
		for metricName := range snap.Metrics {
			names = append(names, metricName)
		}
		t.Fatalf("metric %q not found; have %v", name, names)
	}
	return value
}

func requireMetricFloat(t *testing.T, snap *snapshot.Snapshot, name string, want float64) {
	t.Helper()
	got := metricValue(t, snap, name).Value
	if math.Abs(got-want) > 1e-12 {
		t.Fatalf("metric %s = %.12g, want %.12g", name, got, want)
	}
}

func publishCompleteObservation(t *testing.T, store *snapshot.Store, batchID, modelID, sampleID, class string) *snapshot.Snapshot {
	t.Helper()
	openBatch(t, store, snapshot.OpenBatchOptions{
		BatchID:        batchID,
		EvaluationID:   "test",
		ModelVersionID: modelID,
		SampleIDs:      []string{sampleID},
	})
	report, err := store.IngestBatch(batchID, []snapshot.Event{{
		EventID:    batchID + "-observation",
		BatchID:    batchID,
		Kind:       snapshot.EventObservation,
		SampleID:   sampleID,
		Prediction: class,
		Label:      class,
		Score:      1,
	}})
	requireNoReportErrors(t, report, err)
	snap, err := store.PublishBatch(batchID, snapshot.PublishOptions{PublishedAt: fixedTime})
	if err != nil {
		t.Fatalf("PublishBatch(%s): %v", batchID, err)
	}
	return snap
}

func TestSnapshotMatchesFrozenBatch(t *testing.T) {
	store := newTestStore(t)
	registerModel(t, store, "model-x@v2")
	samples := []string{"u1", "u2", "u3", "u4"}
	openBatch(t, store, snapshot.OpenBatchOptions{
		BatchID:        "batch-consistency",
		EvaluationID:   "eval-1",
		ModelVersionID: "model-x@v2",
		SampleIDs:      samples,
	})

	predictions := []snapshot.Event{
		{EventID: "pred-1", BatchID: "batch-consistency", Seq: 1, Kind: snapshot.EventPrediction, SampleID: "u1", Prediction: "pos", Score: 0.9},
		{EventID: "pred-2", Seq: 2, Kind: snapshot.EventPrediction, SampleID: "u2", Prediction: "neg", Score: 0.8},
		{EventID: "pred-3", Seq: 3, Kind: snapshot.EventPrediction, SampleID: "u3", Prediction: "pos", Score: 0.7},
		{EventID: "pred-4", Seq: 4, Kind: snapshot.EventPrediction, SampleID: "u4", Prediction: "neg", Score: 0.6},
	}
	report, err := store.IngestBatch("batch-consistency", predictions)
	requireNoReportErrors(t, report, err)

	// Exact retry of pred-1 must be idempotent.
	if _, err := store.Ingest(predictions[0]); err != nil {
		t.Fatalf("duplicate ingestion should be accepted as receipt: %v", err)
	}

	lateLabels := []snapshot.Event{
		{EventID: "label-1", Seq: 5, Kind: snapshot.EventLabel, SampleID: "u1", Label: "pos"},
		{EventID: "label-2", Seq: 6, Kind: snapshot.EventLabel, SampleID: "u2", Label: "neg"},
		{EventID: "label-3", Seq: 7, Kind: snapshot.EventLabel, SampleID: "u3", Label: "neg"},
		{EventID: "label-4", Seq: 8, Kind: snapshot.EventLabel, SampleID: "u4", Label: "neg"},
	}
	lateReport, err := store.IngestBatch("batch-consistency", lateLabels)
	requireNoReportErrors(t, lateReport, err)

	snap, err := store.PublishBatch("batch-consistency", snapshot.PublishOptions{PublishedAt: fixedTime})
	if err != nil {
		t.Fatalf("PublishBatch: %v", err)
	}
	if snap.Version != 1 {
		t.Fatalf("snapshot version = %d, want 1", snap.Version)
	}
	if snap.ModelVersionID != "model-x@v2" {
		t.Fatalf("model = %q", snap.ModelVersionID)
	}
	if !strings.HasPrefix(snap.LabelVersionID, "batch-consistency:labels:") {
		t.Fatalf("label version = %q", snap.LabelVersionID)
	}
	if len(snap.SampleSet.IDs) != len(samples) {
		t.Fatalf("sample count = %d, want %d", len(snap.SampleSet.IDs), len(samples))
	}
	for i, sampleID := range samples {
		if snap.SampleSet.IDs[i] != sampleID {
			t.Fatalf("sample[%d] = %q, want %q", i, snap.SampleSet.IDs[i], sampleID)
		}
	}
	if snap.SampleSet.SHA256 == "" {
		t.Fatal("sample digest is empty")
	}
	if err := snap.VerifyChecksum(); err != nil {
		t.Fatalf("checksum: %v", err)
	}

	requireMetricFloat(t, snap, "sample_count", 4)
	requireMetricFloat(t, snap, "prediction_count", 4)
	requireMetricFloat(t, snap, "label_count", 4)
	requireMetricFloat(t, snap, "matched_count", 4)
	requireMetricFloat(t, snap, "correct_count", 3)
	requireMetricFloat(t, snap, "accuracy", 0.75)
	requireMetricFloat(t, snap, "mean_score", 0.75)
	requireMetricFloat(t, snap, "class_pos_support", 1)
	requireMetricFloat(t, snap, "class_pos_predicted", 2)
	requireMetricFloat(t, snap, "class_pos_tp", 1)
	requireMetricFloat(t, snap, "class_pos_fp", 1)
	requireMetricFloat(t, snap, "class_pos_precision", 0.5)
	requireMetricFloat(t, snap, "class_pos_recall", 1)
	requireMetricFloat(t, snap, "class_neg_support", 3)
	requireMetricFloat(t, snap, "class_neg_tp", 2)
	requireMetricFloat(t, snap, "class_neg_fn", 1)
	requireMetricFloat(t, snap, "class_neg_precision", 1)
	requireMetricFloat(t, snap, "class_neg_recall", 2.0/3.0)

	if snap.EventCount != 9 || snap.AppliedCount != 8 || snap.DuplicateCount != 1 {
		t.Fatalf("counts received=%d applied=%d duplicates=%d", snap.EventCount, snap.AppliedCount, snap.DuplicateCount)
	}

	stored, err := store.GetSnapshot(1)
	if err != nil {
		t.Fatalf("GetSnapshot: %v", err)
	}
	stored.Metrics["accuracy"] = snapshot.MetricValue{Kind: "ratio", Value: -1}
	stored.SampleSet.IDs[0] = "mutated"
	again, err := store.GetSnapshot(1)
	if err != nil {
		t.Fatalf("GetSnapshot again: %v", err)
	}
	if again.Metrics["accuracy"].Value != 0.75 || again.SampleSet.IDs[0] != "u1" {
		t.Fatal("returned snapshot clone aliases stored immutable state")
	}
}

func TestSnapshotVersionsAreAppendOnlyAndCannotBeOverwritten(t *testing.T) {
	store := newTestStore(t)
	registerModel(t, store, "model-monotonic")
	first := publishCompleteObservation(t, store, "batch-1", "model-monotonic", "s1", "a")
	second := publishCompleteObservation(t, store, "batch-2", "model-monotonic", "s2", "b")
	if first.Version != 1 || second.Version != 2 {
		t.Fatalf("versions = %d,%d", first.Version, second.Version)
	}

	openBatch(t, store, snapshot.OpenBatchOptions{
		BatchID: "batch-conflict", EvaluationID: "test", ModelVersionID: "model-monotonic", SampleIDs: []string{"s3"},
	})
	report, err := store.IngestBatch("batch-conflict", []snapshot.Event{{
		EventID: "conflict-obs", BatchID: "batch-conflict", Kind: snapshot.EventObservation,
		SampleID: "s3", Prediction: "c", Label: "c",
	}})
	requireNoReportErrors(t, report, err)
	if _, err := store.PublishBatch("batch-conflict", snapshot.PublishOptions{ExpectedLatest: 1}); !errors.Is(err, snapshot.ErrConflict) {
		t.Fatalf("stale ExpectedLatest error = %v, want ErrConflict", err)
	}
	third, err := store.PublishBatch("batch-conflict", snapshot.PublishOptions{})
	if err != nil {
		t.Fatalf("publish after conflict: %v", err)
	}
	if third.Version != 3 {
		t.Fatalf("third version = %d, want 3", third.Version)
	}

	republish, err := store.PublishBatch("batch-2", snapshot.PublishOptions{})
	if err != nil {
		t.Fatalf("republish: %v", err)
	}
	if republish.Version != 2 {
		t.Fatalf("republish version = %d, want 2", republish.Version)
	}
	snapshots := store.ListSnapshots()
	if len(snapshots) != 3 {
		t.Fatalf("snapshot count = %d, want 3", len(snapshots))
	}
	for i, snap := range snapshots {
		if snap.Version != uint64(i+1) {
			t.Fatalf("snapshot order[%d] = %d", i, snap.Version)
		}
	}
	if _, err := store.GetSnapshot(0); !errors.Is(err, snapshot.ErrNotFound) {
		t.Fatalf("GetSnapshot(0) error = %v", err)
	}
	if _, err := store.GetSnapshot(99); !errors.Is(err, snapshot.ErrNotFound) {
		t.Fatalf("GetSnapshot(99) error = %v", err)
	}

	if _, err := store.RegisterLabel("labels-v1", map[string]string{"x": "a"}); err != nil {
		t.Fatal(err)
	}
	if _, err := store.RegisterLabel("labels-v2", map[string]string{"x": "a", "y": "b"}); err != nil {
		t.Fatal(err)
	}
	openBatch(t, store, snapshot.OpenBatchOptions{
		BatchID: "batch-label-fence", EvaluationID: "test", ModelVersionID: "model-monotonic",
		LabelVersionID: "labels-v2", SampleIDs: []string{"x"},
	})
	if err := store.AttachLabelVersion("batch-label-fence", "labels-v1"); !errors.Is(err, snapshot.ErrConflict) {
		t.Fatalf("attach older label error = %v, want ErrConflict", err)
	}
	if err := store.AttachLabelVersion("batch-label-fence", "labels-v2"); err != nil {
		t.Fatalf("attach current label: %v", err)
	}
}

func TestLateLabelAfterFreezeCreatesNewSnapshot(t *testing.T) {
	store := newTestStore(t)
	registerModel(t, store, "model-late")
	samples := []string{"s1", "s2"}
	openBatch(t, store, snapshot.OpenBatchOptions{
		BatchID: "late-batch-1", EvaluationID: "late", ModelVersionID: "model-late", SampleIDs: samples,
	})
	events := []snapshot.Event{
		{EventID: "late-p1", Seq: 1, Kind: snapshot.EventPrediction, SampleID: "s1", Prediction: "cat"},
		{EventID: "late-p2", Seq: 2, Kind: snapshot.EventPrediction, SampleID: "s2", Prediction: "dog"},
		{EventID: "late-l1", Seq: 3, Kind: snapshot.EventLabel, SampleID: "s1", Label: "cat"},
		{EventID: "late-l2", Seq: 4, Kind: snapshot.EventLabel, SampleID: "s2", Label: "cat"},
	}
	lateFirstReport, err := store.IngestBatch("late-batch-1", events)
	requireNoReportErrors(t, lateFirstReport, err)
	first, err := store.PublishBatch("late-batch-1", snapshot.PublishOptions{PublishedAt: fixedTime})
	if err != nil {
		t.Fatal(err)
	}
	requireMetricFloat(t, first, "accuracy", 0.5)
	firstLabelDigest := first.LabelDigest

	_, err = store.Ingest(snapshot.Event{
		EventID: "very-late-label", BatchID: "late-batch-1", Seq: 5, Kind: snapshot.EventLabel,
		SampleID: "s2", Label: "dog",
	})
	if !errors.Is(err, snapshot.ErrBatchFrozen) {
		t.Fatalf("late event after publish error = %v, want ErrBatchFrozen", err)
	}

	openBatch(t, store, snapshot.OpenBatchOptions{
		BatchID: "late-batch-2", EvaluationID: "late", ModelVersionID: "model-late", SampleIDs: samples,
	})
	corrected := []snapshot.Event{
		{EventID: "late2-p1", Seq: 1, Kind: snapshot.EventPrediction, SampleID: "s1", Prediction: "cat"},
		{EventID: "late2-p2", Seq: 2, Kind: snapshot.EventPrediction, SampleID: "s2", Prediction: "dog"},
		{EventID: "late2-l1", Seq: 3, Kind: snapshot.EventLabel, SampleID: "s1", Label: "cat"},
		{EventID: "late2-l2", Seq: 4, Kind: snapshot.EventLabel, SampleID: "s2", Label: "dog"},
	}
	lateSecondReport, err := store.IngestBatch("late-batch-2", corrected)
	requireNoReportErrors(t, lateSecondReport, err)
	second, err := store.PublishBatch("late-batch-2", snapshot.PublishOptions{PublishedAt: fixedTime})
	if err != nil {
		t.Fatal(err)
	}
	if second.Version != 2 {
		t.Fatalf("second version = %d", second.Version)
	}
	requireMetricFloat(t, second, "accuracy", 1)
	if second.LabelDigest == firstLabelDigest {
		t.Fatal("corrected late labels reused the old label digest")
	}
	old, err := store.GetSnapshot(1)
	if err != nil {
		t.Fatal(err)
	}
	requireMetricFloat(t, old, "accuracy", 0.5)
	if old.LabelDigest != firstLabelDigest {
		t.Fatal("old snapshot label digest was rewritten")
	}
}

func TestDuplicateEventsAndConcurrentMetricUpdates(t *testing.T) {
	store := newTestStore(t)
	registerModel(t, store, "model-concurrent")
	openBatch(t, store, snapshot.OpenBatchOptions{
		BatchID: "concurrency", EvaluationID: "concurrency", ModelVersionID: "model-concurrent", SampleIDs: []string{"s1"},
	})
	completeReport, err := store.IngestBatch("concurrency", []snapshot.Event{{
		EventID: "complete-observation", BatchID: "concurrency", Kind: snapshot.EventObservation,
		SampleID: "s1", Prediction: "ok", Label: "ok",
	}})
	requireNoReportErrors(t, completeReport, err)

	var wg sync.WaitGroup
	errorChannel := make(chan error, 80)
	for worker := 0; worker < 16; worker++ {
		wg.Add(1)
		go func(workerID int) {
			defer wg.Done()
			events := make([]snapshot.Event, 100)
			for i := range events {
				events[i] = snapshot.Event{
					EventID: fmt.Sprintf("worker-%d-event-%d", workerID, i),
					BatchID: "concurrency",
					Kind:    snapshot.EventMetric,
					Metric:  "worker_sum",
					Op:      "sum",
					Value:   1,
				}
			}
			report, err := store.IngestBatch("concurrency", events)
			if err != nil {
				errorChannel <- err
				return
			}
			if len(report.Errors) != 0 {
				errorChannel <- fmt.Errorf("%s", report.Errors[0].Err)
			}
		}(worker)
	}

	for caller := 0; caller < 64; caller++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			_, err := store.Ingest(snapshot.Event{
				EventID: "same-duplicate-metric", BatchID: "concurrency", Kind: snapshot.EventMetric,
				Metric: "duplicate_metric", Op: "sum", Value: 42,
			})
			if err != nil {
				errorChannel <- err
			}
		}()
	}
	wg.Wait()
	close(errorChannel)
	for err := range errorChannel {
		if err != nil {
			t.Fatalf("concurrent ingestion: %v", err)
		}
	}

	snap, err := store.PublishBatch("concurrency", snapshot.PublishOptions{})
	if err != nil {
		t.Fatalf("publish concurrent batch: %v", err)
	}
	requireMetricFloat(t, snap, "worker_sum", 1600)
	requireMetricFloat(t, snap, "duplicate_metric", 42)
	if snap.DuplicateCount != 63 {
		t.Fatalf("duplicate count = %d, want 63", snap.DuplicateCount)
	}
	if snap.AppliedCount != 1602 {
		t.Fatalf("applied count = %d, want 1602", snap.AppliedCount)
	}
}

func TestMixedModelVersionIsRejectedAndRollbackIsAppendOnly(t *testing.T) {
	store := newTestStore(t)
	registerModel(t, store, "model-new@v2")
	registerModel(t, store, "model-old@v0")
	openBatch(t, store, snapshot.OpenBatchOptions{
		BatchID: "mixed-batch", EvaluationID: "rollback", ModelVersionID: "model-new@v2", SampleIDs: []string{"s1"},
	})
	report, err := store.IngestBatch("mixed-batch", []snapshot.Event{{
		EventID: "wrong-model-event", BatchID: "mixed-batch", Seq: 1, Kind: snapshot.EventPrediction,
		ModelVersionID: "model-old@v0", SampleID: "s1", Prediction: "old",
	}})
	if err != nil {
		t.Fatal(err)
	}
	if len(report.Errors) != 1 || !strings.Contains(report.Errors[0].Error(), snapshot.ErrModelMismatch.Error()) {
		t.Fatalf("model mismatch report = %+v", report.Errors)
	}
	stats := store.Stats()
	if stats.AppliedEvents != 0 {
		t.Fatalf("rejected mixed-model event was applied; applied=%d", stats.AppliedEvents)
	}

	newSnap := publishCompleteObservation(t, store, "new-batch", "model-new@v2", "new-sample", "new")
	oldSnap := publishCompleteObservation(t, store, "rollback-batch", "model-old@v0", "old-sample", "old")
	// publishCompleteObservation uses fixed time but no rollback marker; publish
	// a third snapshot through the rollback path to exercise the metadata.
	openBatch(t, store, snapshot.OpenBatchOptions{
		BatchID: "rollback-marker", EvaluationID: "rollback", ModelVersionID: "model-old@v0", SampleIDs: []string{"rb"},
	})
	rollbackReport, err := store.IngestBatch("rollback-marker", []snapshot.Event{{
		EventID: "rollback-obs", BatchID: "rollback-marker", Kind: snapshot.EventObservation,
		SampleID: "rb", Prediction: "old", Label: "old",
	}})
	requireNoReportErrors(t, rollbackReport, err)
	rollbackSnap, err := store.PublishBatch("rollback-marker", snapshot.PublishOptions{
		Rollback: &snapshot.RollbackInfo{FromSnapshotVersion: newSnap.Version, Reason: "operator rollback"},
	})
	if err != nil {
		t.Fatal(err)
	}
	if rollbackSnap.Version != 3 || rollbackSnap.ModelVersionID != "model-old@v0" {
		t.Fatalf("rollback snapshot version=%d model=%s", rollbackSnap.Version, rollbackSnap.ModelVersionID)
	}
	if rollbackSnap.Rollback == nil || rollbackSnap.Rollback.FromSnapshotVersion != newSnap.Version {
		t.Fatalf("rollback metadata = %+v", rollbackSnap.Rollback)
	}
	unchanged, err := store.GetSnapshot(newSnap.Version)
	if err != nil {
		t.Fatal(err)
	}
	if unchanged.ModelVersionID != "model-new@v2" || unchanged.Rollback != nil {
		t.Fatal("older/newer snapshot history was modified by rollback publication")
	}
	if oldSnap.Version != 2 || oldSnap.ModelVersionID != "model-old@v0" {
		t.Fatal("old model batch should remain a normal append-only snapshot")
	}
}

func TestDeletedVersionsKeepSnapshotsReadOnlyAndRecoverable(t *testing.T) {
	dataDir := t.TempDir()
	store, err := snapshot.NewStore(snapshot.Options{DataDir: dataDir})
	if err != nil {
		t.Fatal(err)
	}
	registerModel(t, store, "model-delete")
	labels := map[string]string{"d1": "yes", "d2": "no"}
	if _, err := store.RegisterLabel("label-delete", labels); err != nil {
		t.Fatal(err)
	}
	openBatch(t, store, snapshot.OpenBatchOptions{
		BatchID: "delete-batch", EvaluationID: "delete", ModelVersionID: "model-delete",
		LabelVersionID: "label-delete", SampleIDs: []string{"d1", "d2"},
	})
	deleteReport, err := store.IngestBatch("delete-batch", []snapshot.Event{
		{EventID: "del-p1", Seq: 1, Kind: snapshot.EventPrediction, SampleID: "d1", Prediction: "yes"},
		{EventID: "del-p2", Seq: 2, Kind: snapshot.EventPrediction, SampleID: "d2", Prediction: "no"},
	})
	requireNoReportErrors(t, deleteReport, err)
	snap, err := store.PublishBatch("delete-batch", snapshot.PublishOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if err := store.DeleteModel("model-delete"); err != nil {
		t.Fatal(err)
	}
	if err := store.DeleteLabel("label-delete"); err != nil {
		t.Fatal(err)
	}
	if err := store.Close(); err != nil {
		t.Fatal(err)
	}

	snapshotPath := filepath.Join(dataDir, "snapshots", "00000001.json")
	info, err := os.Stat(snapshotPath)
	if err != nil {
		t.Fatalf("snapshot file missing: %v", err)
	}
	if perm := info.Mode().Perm(); perm != 0o444 {
		t.Fatalf("snapshot file permissions = %o, want 0444", perm)
	}

	reopened, err := snapshot.NewStore(snapshot.Options{DataDir: dataDir})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = reopened.Close() })
	got, err := reopened.GetSnapshot(snap.Version)
	if err != nil {
		t.Fatalf("historical snapshot after restart: %v", err)
	}
	if got.Checksum != snap.Checksum || got.LabelDigest != snap.LabelDigest || len(got.Metrics) != len(snap.Metrics) {
		t.Fatal("recovered snapshot differs from published snapshot")
	}
	if _, err := reopened.OpenBatch(snapshot.OpenBatchOptions{
		BatchID: "after-delete", ModelVersionID: "model-delete", SampleIDs: []string{"d1"},
	}); !errors.Is(err, snapshot.ErrVersionDeleted) {
		t.Fatalf("open batch with deleted model error = %v, want ErrVersionDeleted", err)
	}
	if _, err := reopened.GetSnapshot(1); err != nil {
		t.Fatalf("deleted version removed historical snapshot: %v", err)
	}
}

func TestRecoveryDoesNotAccumulateOldEvents(t *testing.T) {
	dataDir := t.TempDir()
	first, err := snapshot.NewStore(snapshot.Options{DataDir: dataDir})
	if err != nil {
		t.Fatal(err)
	}
	registerModel(t, first, "model-recovery")
	events := []snapshot.Event{
		{EventID: "rec-p1", BatchID: "rec-batch", Seq: 10, Kind: snapshot.EventPrediction, SampleID: "r1", Prediction: "a"},
		{EventID: "rec-p2", BatchID: "rec-batch", Seq: 20, Kind: snapshot.EventPrediction, SampleID: "r2", Prediction: "b"},
		{EventID: "rec-l1", BatchID: "rec-batch", Seq: 30, Kind: snapshot.EventLabel, SampleID: "r1", Label: "a"},
		{EventID: "rec-l2", BatchID: "rec-batch", Seq: 40, Kind: snapshot.EventLabel, SampleID: "r2", Label: "b"},
	}
	openBatch(t, first, snapshot.OpenBatchOptions{
		BatchID: "rec-batch", EvaluationID: "recovery", ModelVersionID: "model-recovery", SampleIDs: []string{"r1", "r2"},
	})
	replaySetupReport, err := first.IngestBatch("rec-batch", events)
	requireNoReportErrors(t, replaySetupReport, err)
	if err := first.Close(); err != nil {
		t.Fatal(err)
	}

	recovered, err := snapshot.NewStore(snapshot.Options{DataDir: dataDir})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = recovered.Close() })
	stats := recovered.Stats()
	if stats.AppliedEvents != 4 {
		t.Fatalf("replayed applied events = %d, want 4", stats.AppliedEvents)
	}

	duplicateReport, err := recovered.IngestBatch("rec-batch", events)
	requireNoReportErrors(t, duplicateReport, err)
	if duplicateReport.Duplicates != 4 || duplicateReport.Applied != 0 {
		t.Fatalf("replayed duplicates report = %+v", duplicateReport)
	}

	oldEvents := []snapshot.Event{
		{EventID: "old-new-1", BatchID: "rec-batch", Seq: 1, Kind: snapshot.EventPrediction, SampleID: "r1", Prediction: "z"},
		{EventID: "old-new-2", BatchID: "rec-batch", Seq: 2, Kind: snapshot.EventPrediction, SampleID: "r2", Prediction: "z"},
		{EventID: "old-new-3", BatchID: "rec-batch", Seq: 3, Kind: snapshot.EventLabel, SampleID: "r1", Label: "z"},
		{EventID: "old-new-4", BatchID: "rec-batch", Seq: 4, Kind: snapshot.EventLabel, SampleID: "r2", Label: "z"},
	}
	staleReport, err := recovered.IngestBatch("rec-batch", oldEvents)
	if err != nil {
		t.Fatalf("stale ingestion call: %v", err)
	}
	if staleReport.Stale != 4 || len(staleReport.Errors) != 4 {
		t.Fatalf("stale report = %+v", staleReport)
	}

	snap, err := recovered.PublishBatch("rec-batch", snapshot.PublishOptions{PublishedAt: fixedTime})
	if err != nil {
		t.Fatalf("publish recovered batch: %v", err)
	}
	if snap.Version != 1 {
		t.Fatalf("recovered first snapshot version = %d, want 1", snap.Version)
	}
	requireMetricFloat(t, snap, "accuracy", 1)
	if snap.AppliedCount != 4 || snap.DuplicateCount != 4 || snap.StaleCount != 4 {
		t.Fatalf("recovery counts applied=%d duplicates=%d stale=%d", snap.AppliedCount, snap.DuplicateCount, snap.StaleCount)
	}

	third, err := snapshot.NewStore(snapshot.Options{DataDir: dataDir})
	if err != nil {
		t.Fatal(err)
	}
	defer third.Close()
	again, err := third.GetSnapshot(1)
	if err != nil {
		t.Fatalf("snapshot after second restart: %v", err)
	}
	if again.Checksum != snap.Checksum {
		t.Fatal("snapshot checksum changed after restart")
	}
}

func TestLabelDigestUsesCanonicalJSON(t *testing.T) {
	labels := map[string]string{"a": "1", "b": "2"}
	digest := sha256.Sum256([]byte(`{"a":"1","b":"2"}`))
	store := newTestStore(t)
	record, err := store.RegisterLabel("canonical-labels", labels)
	if err != nil {
		t.Fatal(err)
	}
	if record.Digest != hex.EncodeToString(digest[:]) {
		t.Fatalf("label digest = %s", record.Digest)
	}
}
