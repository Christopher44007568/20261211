package snapshot

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sync"
	"time"
)

// Options configures the store. An empty DataDir keeps all state in memory.
type Options struct {
	DataDir string
	Now     func() time.Time
}

// Store is the versioned snapshot platform core. All public mutation methods
// use the store metadata lock; per-batch locks protect high-frequency event
// application.
type Store struct {
	mu sync.RWMutex

	dataDir string
	now     func() time.Time
	wal     *WAL

	models  map[string]*ModelVersion
	labels  map[string]*LabelVersion
	batches map[string]*Batch

	snapshots       []*Snapshot
	snapshotByVer   map[uint64]*Snapshot
	nextSnapshot    uint64
	latestVersion   uint64
	versionSequence uint64
}

// NewStore creates an in-memory store or opens a durable directory.
func NewStore(options Options) (*Store, error) {
	now := options.Now
	if now == nil {
		now = time.Now
	}
	store := &Store{
		dataDir:       options.DataDir,
		now:           now,
		models:        make(map[string]*ModelVersion),
		labels:        make(map[string]*LabelVersion),
		batches:       make(map[string]*Batch),
		snapshotByVer: make(map[uint64]*Snapshot),
		nextSnapshot:  1,
	}
	if options.DataDir == "" {
		return store, nil
	}

	if err := os.MkdirAll(filepath.Join(options.DataDir, "snapshots"), 0o755); err != nil {
		return nil, err
	}
	walPath := filepath.Join(options.DataDir, walFileName)
	records, err := readWALRecords(walPath)
	if err != nil {
		return nil, err
	}
	wal, err := openWAL(walPath)
	if err != nil {
		return nil, err
	}
	store.wal = wal
	for _, record := range records {
		if err := store.replay(record); err != nil {
			_ = wal.Close()
			return nil, fmt.Errorf("replay WAL record %s: %w", record.Type, err)
		}
	}
	return store, nil
}

// Close flushes durable logs. In-memory stores are safe to close repeatedly.
func (s *Store) Close() error {
	if s.wal == nil {
		return nil
	}
	return s.wal.Close()
}

func (s *Store) currentTime() time.Time {
	if s.now == nil {
		return time.Now().UTC()
	}
	return s.now().UTC()
}

func (s *Store) appendWAL(record walRecord) error {
	record.At = s.currentTime()
	return s.wal.Append(record)
}

// RegisterModel registers an immutable model release. Identical repeated
// registration is idempotent.
func (s *Store) RegisterModel(id, digest string) (*ModelVersion, error) {
	if err := validateIdentifier(id, "model_version_id"); err != nil {
		return nil, err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if existing, ok := s.models[id]; ok {
		if existing.Digest != digest {
			return nil, fmt.Errorf("%w: %s", ErrDuplicateVersion, id)
		}
		return existing.CloneModel(), nil
	}
	s.versionSequence++
	record := &ModelVersion{
		ID:        id,
		Digest:    digest,
		Sequence:  s.versionSequence,
		CreatedAt: s.currentTime(),
	}
	s.models[id] = record
	if err := s.appendWAL(walRecord{Type: "model_register", Model: record}); err != nil {
		return nil, err
	}
	return record.CloneModel(), nil
}

// RegisterLabel registers an immutable label version. Label maps are copied.
func (s *Store) RegisterLabel(id string, labels map[string]string) (*LabelVersion, error) {
	if err := validateIdentifier(id, "label_version_id"); err != nil {
		return nil, err
	}
	labelsCopy := copyStringMap(labels)
	digest := canonicalDigest(labelsCopy)
	s.mu.Lock()
	defer s.mu.Unlock()
	if existing, ok := s.labels[id]; ok {
		if existing.Digest != digest {
			return nil, fmt.Errorf("%w: %s", ErrDuplicateVersion, id)
		}
		return existing.CloneLabel(), nil
	}
	s.versionSequence++
	record := &LabelVersion{
		ID:        id,
		Labels:    labelsCopy,
		Digest:    digest,
		Sequence:  s.versionSequence,
		CreatedAt: s.currentTime(),
	}
	s.labels[id] = record
	if err := s.appendWAL(walRecord{Type: "label_register", Label: record}); err != nil {
		return nil, err
	}
	return record.CloneLabel(), nil
}

// DeleteModel marks a model version deleted. Published snapshots retain their
// embedded identity and values and remain readable.
func (s *Store) DeleteModel(id string) error {
	if err := validateIdentifier(id, "model_version_id"); err != nil {
		return err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	record, ok := s.models[id]
	if !ok {
		return fmt.Errorf("%w: model %s", ErrNotFound, id)
	}
	if !record.Deleted {
		now := s.currentTime()
		record.Deleted = true
		record.DeletedAt = &now
		if err := s.appendWAL(walRecord{Type: "version_delete", Kind: "model", ID: id}); err != nil {
			return err
		}
	}
	return nil
}

// DeleteLabel marks a label version deleted without removing snapshots.
func (s *Store) DeleteLabel(id string) error {
	if err := validateIdentifier(id, "label_version_id"); err != nil {
		return err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	record, ok := s.labels[id]
	if !ok {
		return fmt.Errorf("%w: label %s", ErrNotFound, id)
	}
	if !record.Deleted {
		now := s.currentTime()
		record.Deleted = true
		record.DeletedAt = &now
		if err := s.appendWAL(walRecord{Type: "version_delete", Kind: "label", ID: id}); err != nil {
			return err
		}
	}
	return nil
}

// OpenBatch creates a batch pinned to one model version and one ordered sample
// set. A label version may be attached later before publication.
func (s *Store) OpenBatch(options OpenBatchOptions) (*BatchSpec, error) {
	if err := validateIdentifier(options.BatchID, "batch_id"); err != nil {
		return nil, err
	}
	if err := validateIdentifier(options.ModelVersionID, "model_version_id"); err != nil {
		return nil, err
	}
	if len(options.SampleIDs) == 0 {
		return nil, fmt.Errorf("%w: sample set must not be empty", ErrInvalidArgument)
	}
	seenSamples := make(map[string]struct{}, len(options.SampleIDs))
	for _, sampleID := range options.SampleIDs {
		if sampleID == "" {
			return nil, fmt.Errorf("%w: sample id must not be empty", ErrInvalidArgument)
		}
		if _, exists := seenSamples[sampleID]; exists {
			return nil, fmt.Errorf("%w: duplicate sample id %s", ErrInvalidArgument, sampleID)
		}
		seenSamples[sampleID] = struct{}{}
	}
	evaluationID := options.EvaluationID
	if evaluationID == "" {
		evaluationID = options.BatchID
	}
	createdAt := options.CreatedAt
	if createdAt.IsZero() {
		createdAt = s.currentTime()
	}

	s.mu.Lock()
	defer s.mu.Unlock()
	if existing, ok := s.batches[options.BatchID]; ok {
		if existing.spec.ModelVersionID != options.ModelVersionID ||
			existing.spec.EvaluationID != evaluationID ||
			!equalStringSlice(existing.spec.SampleIDs, options.SampleIDs) {
			return nil, fmt.Errorf("%w: batch %s already exists with different specification", ErrDuplicateVersion, options.BatchID)
		}
		return cloneBatchSpec(&existing.spec), nil
	}
	model, ok := s.models[options.ModelVersionID]
	if !ok {
		return nil, fmt.Errorf("%w: model %s", ErrNotFound, options.ModelVersionID)
	}
	if model.Deleted {
		return nil, fmt.Errorf("%w: model %s", ErrVersionDeleted, options.ModelVersionID)
	}
	if options.LabelVersionID != "" {
		label, ok := s.labels[options.LabelVersionID]
		if !ok {
			return nil, fmt.Errorf("%w: label %s", ErrNotFound, options.LabelVersionID)
		}
		if label.Deleted {
			return nil, fmt.Errorf("%w: label %s", ErrVersionDeleted, options.LabelVersionID)
		}
	}

	spec := BatchSpec{
		BatchID:        options.BatchID,
		EvaluationID:   evaluationID,
		ModelVersionID: options.ModelVersionID,
		LabelVersionID: options.LabelVersionID,
		SampleIDs:      append([]string(nil), options.SampleIDs...),
		SampleDigest:   sampleSetDigest(options.SampleIDs),
		CreatedAt:      createdAt,
	}
	batch := newBatch(spec)
	s.batches[spec.BatchID] = batch
	if err := s.appendWAL(walRecord{Type: "batch_open", Batch: &spec}); err != nil {
		delete(s.batches, spec.BatchID)
		return nil, err
	}
	return cloneBatchSpec(&spec), nil
}

// AttachLabelVersion binds an immutable label version to an open batch. A
// lower registration sequence cannot replace an already attached newer label
// version.
func (s *Store) AttachLabelVersion(batchID, labelVersionID string) error {
	if err := validateIdentifier(batchID, "batch_id"); err != nil {
		return err
	}
	if err := validateIdentifier(labelVersionID, "label_version_id"); err != nil {
		return err
	}
	s.mu.RLock()
	batch, ok := s.batches[batchID]
	s.mu.RUnlock()
	if !ok {
		return fmt.Errorf("%w: batch %s", ErrNotFound, batchID)
	}

	batch.mu.Lock()
	defer batch.mu.Unlock()
	if batch.published != nil {
		return fmt.Errorf("%w: %s", ErrBatchFrozen, batchID)
	}

	s.mu.RLock()
	defer s.mu.RUnlock()
	requested, ok := s.labels[labelVersionID]
	if !ok {
		return fmt.Errorf("%w: label %s", ErrNotFound, labelVersionID)
	}
	if batch.spec.LabelVersionID != "" && batch.spec.LabelVersionID != labelVersionID {
		current, ok := s.labels[batch.spec.LabelVersionID]
		if ok && requested.Sequence < current.Sequence {
			return fmt.Errorf("%w: label %s sequence %d is older than attached %s sequence %d",
				ErrConflict, labelVersionID, requested.Sequence, current.ID, current.Sequence)
		}
	}
	batch.spec.LabelVersionID = labelVersionID
	return nil
}

// Ingest applies one event.
func (s *Store) Ingest(event Event) (Receipt, error) {
	report, err := s.IngestBatch(event.BatchID, []Event{event})
	if err != nil {
		return Receipt{}, err
	}
	if len(report.Errors) > 0 {
		return Receipt{EventID: event.EventID, BatchID: event.BatchID}, report.Errors[0]
	}
	// The single-event path returns the receipt represented by the report counters.
	receipt := Receipt{EventID: event.EventID, BatchID: event.BatchID}
	if report.Duplicates > 0 {
		receipt.Duplicate = true
	}
	if report.Stale > 0 {
		receipt.Stale = true
	}
	if report.Applied > 0 {
		receipt.Applied = true
	}
	return receipt, nil
}

// IngestBatch applies an ordered batch of events under one batch lock. Invalid
// events are reported without preventing valid events in the same call.
func (s *Store) IngestBatch(batchID string, events []Event) (*BatchReport, error) {
	if batchID == "" {
		return nil, fmt.Errorf("%w: batch_id is required", ErrInvalidArgument)
	}
	s.mu.RLock()
	batch, ok := s.batches[batchID]
	s.mu.RUnlock()
	if !ok {
		return nil, fmt.Errorf("%w: batch %s", ErrNotFound, batchID)
	}

	report := &BatchReport{BatchID: batchID}
	batch.mu.Lock()
	defer batch.mu.Unlock()
	for index := range events {
		event := events[index]
		event.BatchID = batchID
		if event.EventID == "" {
			event.EventID = fmt.Sprintf("%s:event-%d-%d", batchID, batch.received+1, time.Now().UnixNano())
		}
		report.Received++
		batch.received++

		if event.ModelVersionID != "" && event.ModelVersionID != batch.spec.ModelVersionID {
			report.Errors = append(report.Errors, EventError{Index: index, EventID: event.EventID, Err: ErrModelMismatch, Message: ErrModelMismatch.Error()})
			continue
		}
		if event.LabelVersionID != "" && batch.spec.LabelVersionID != "" &&
			event.LabelVersionID != batch.spec.LabelVersionID {
			report.Errors = append(report.Errors, EventError{Index: index, EventID: event.EventID, Err: ErrLabelMismatch, Message: ErrLabelMismatch.Error()})
			continue
		}

		receipt, err := batch.applyLocked(event)
		if receipt.Applied {
			report.Applied++
		}
		if receipt.Duplicate {
			report.Duplicates++
		}
		if receipt.Stale {
			report.Stale++
		}
		if err != nil {
			report.Errors = append(report.Errors, EventError{Index: index, EventID: event.EventID, Err: err, Message: err.Error()})
		}
		if receipt.Applied && s.wal != nil {
			recordEvent := event
			if appendErr := s.wal.Append(walRecord{Type: "event", Event: &recordEvent}); appendErr != nil {
				return report, appendErr
			}
		}
	}
	return report, nil
}

// PublishBatch freezes the batch, computes deterministic metrics, assigns the
// next monotonic snapshot version, and appends the immutable snapshot.
func (s *Store) PublishBatch(batchID string, options PublishOptions) (*Snapshot, error) {
	if err := validateIdentifier(batchID, "batch_id"); err != nil {
		return nil, err
	}
	s.mu.RLock()
	batch, ok := s.batches[batchID]
	s.mu.RUnlock()
	if !ok {
		return nil, fmt.Errorf("%w: batch %s", ErrNotFound, batchID)
	}

	batch.mu.Lock()
	defer batch.mu.Unlock()
	if batch.published != nil {
		return batch.published.Clone(), nil
	}

	s.mu.Lock()
	defer s.mu.Unlock()
	if options.ExpectedLatest != 0 && options.ExpectedLatest != s.latestVersion {
		return nil, fmt.Errorf("%w: expected latest %d, actual %d", ErrConflict, options.ExpectedLatest, s.latestVersion)
	}

	labelVersionID := batch.spec.LabelVersionID
	if options.LabelVersionID != "" {
		requestedLabel, ok := s.labels[options.LabelVersionID]
		if !ok {
			return nil, fmt.Errorf("%w: label %s", ErrNotFound, options.LabelVersionID)
		}
		if batch.spec.LabelVersionID != "" && batch.spec.LabelVersionID != options.LabelVersionID {
			currentLabel := s.labels[batch.spec.LabelVersionID]
			if currentLabel != nil && requestedLabel.Sequence < currentLabel.Sequence {
				return nil, fmt.Errorf("%w: old label version cannot replace newer label version", ErrConflict)
			}
		}
		batch.spec.LabelVersionID = options.LabelVersionID
		labelVersionID = options.LabelVersionID
	}
	var effectiveLabels map[string]string
	var labelDigest string
	if labelVersionID != "" {
		label, ok := s.labels[labelVersionID]
		if !ok {
			return nil, fmt.Errorf("%w: label %s", ErrNotFound, labelVersionID)
		}
		effectiveLabels = label.Labels
		labelDigest = label.Digest
	} else {
		effectiveLabels = batch.currentLabelMap()
		s.versionSequence++
		labelVersionID = fmt.Sprintf("%s:labels:%d", batchID, s.versionSequence)
		labelRecord := &LabelVersion{
			ID:        labelVersionID,
			Labels:    copyStringMap(effectiveLabels),
			Digest:    canonicalDigest(effectiveLabels),
			Sequence:  s.versionSequence,
			CreatedAt: s.currentTime(),
		}
		s.labels[labelVersionID] = labelRecord
		labelDigest = labelRecord.Digest
		if err := s.appendWAL(walRecord{Type: "label_register", Label: labelRecord}); err != nil {
			return nil, err
		}
	}

	if problems := batch.coverageErrors(effectiveLabels); len(problems) > 0 && !options.AllowIncomplete {
		return nil, fmt.Errorf("%w: batch %s: %s", ErrIncompleteBatch, batchID, joinProblems(problems))
	}

	model := s.models[batch.spec.ModelVersionID]
	modelDigest := ""
	if model != nil {
		modelDigest = model.Digest
	}
	publishedAt := options.PublishedAt
	if publishedAt.IsZero() {
		publishedAt = s.currentTime()
	}
	rollback := options.Rollback
	if rollback != nil {
		rollback = &RollbackInfo{
			FromSnapshotVersion: rollback.FromSnapshotVersion,
			ModelVersionID:      rollback.ModelVersionID,
			Reason:              rollback.Reason,
			CreatedAt:           publishedAt,
		}
		if rollback.ModelVersionID == "" {
			rollback.ModelVersionID = batch.spec.ModelVersionID
		}
	}

	snapshot := &Snapshot{
		Version:        s.nextSnapshot,
		EvaluationID:   batch.spec.EvaluationID,
		BatchID:        batchID,
		ModelVersionID: batch.spec.ModelVersionID,
		LabelVersionID: labelVersionID,
		ModelDigest:    modelDigest,
		LabelDigest:    labelDigest,
		SampleSet: SampleSet{
			IDs:    append([]string(nil), batch.spec.SampleIDs...),
			Count:  len(batch.spec.SampleIDs),
			SHA256: batch.spec.SampleDigest,
		},
		Metrics:        batch.computeMetrics(effectiveLabels),
		EventCount:     batch.received,
		AppliedCount:   batch.applied,
		DuplicateCount: batch.duplicates,
		StaleCount:     batch.stale,
		PublishedAt:    publishedAt,
		Rollback:       rollback,
	}
	snapshot.Checksum = ChecksumOf(snapshot)

	s.snapshots = append(s.snapshots, snapshot)
	s.snapshotByVer[snapshot.Version] = snapshot
	s.nextSnapshot++
	s.latestVersion = snapshot.Version
	batch.spec.LabelVersionID = labelVersionID
	batch.published = snapshot

	// Release high-frequency per-sample and deduplication state after freezing.
	// The snapshot retains all externally visible results and sample identity.
	batch.samples = nil
	batch.seenEvents = nil
	batch.metrics = nil

	if err := s.appendWAL(walRecord{Type: "snapshot_published", Snapshot: snapshot}); err != nil {
		return nil, err
	}
	if s.dataDir != "" {
		if err := writeSnapshotFile(s.dataDir, snapshot); err != nil {
			return nil, err
		}
		if err := s.wal.Sync(); err != nil {
			return nil, err
		}
	}
	return snapshot.Clone(), nil
}

// GetSnapshot returns a verified deep copy of one immutable snapshot.
func (s *Store) GetSnapshot(version uint64) (*Snapshot, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	snapshot, ok := s.snapshotByVer[version]
	if !ok {
		return nil, fmt.Errorf("%w: snapshot %d", ErrNotFound, version)
	}
	if err := snapshot.VerifyChecksum(); err != nil {
		return nil, err
	}
	return snapshot.Clone(), nil
}

// LatestSnapshot returns the highest appended snapshot version.
func (s *Store) LatestSnapshot() (*Snapshot, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	if s.latestVersion == 0 {
		return nil, fmt.Errorf("%w: no snapshots", ErrNotFound)
	}
	return s.snapshotByVer[s.latestVersion].Clone(), nil
}

// ListSnapshots returns all snapshots in append order.
func (s *Store) ListSnapshots() []*Snapshot {
	s.mu.RLock()
	defer s.mu.RUnlock()
	result := make([]*Snapshot, 0, len(s.snapshots))
	for _, snapshot := range s.snapshots {
		result = append(result, snapshot.Clone())
	}
	return result
}

// Stats returns current cardinality. Active event state is counted per batch;
// published batches retain only their frozen snapshot metadata.
func (s *Store) Stats() StoreStats {
	s.mu.RLock()
	stats := StoreStats{
		Models:        len(s.models),
		LabelVersions: len(s.labels),
		Batches:       len(s.batches),
		Snapshots:     len(s.snapshots),
		LatestVersion: s.latestVersion,
	}
	batches := make([]*Batch, 0, len(s.batches))
	for _, batch := range s.batches {
		batches = append(batches, batch)
	}
	s.mu.RUnlock()

	for _, batch := range batches {
		batch.mu.Lock()
		stats.AppliedEvents += batch.applied
		stats.DuplicateEvents += batch.duplicates
		stats.StaleEvents += batch.stale
		batch.mu.Unlock()
	}
	return stats
}

func (s *Store) replay(record walRecord) error {
	switch record.Type {
	case "model_register":
		if record.Model == nil {
			return fmt.Errorf("missing model")
		}
		s.models[record.Model.ID] = record.Model
		if record.Model.Sequence > s.versionSequence {
			s.versionSequence = record.Model.Sequence
		}
	case "label_register":
		if record.Label == nil {
			return fmt.Errorf("missing label")
		}
		s.labels[record.Label.ID] = record.Label
		if record.Label.Sequence > s.versionSequence {
			s.versionSequence = record.Label.Sequence
		}
	case "version_delete":
		now := record.At
		if record.Kind == "model" {
			if model, ok := s.models[record.ID]; ok {
				model.Deleted = true
				model.DeletedAt = &now
			}
		} else if record.Kind == "label" {
			if label, ok := s.labels[record.ID]; ok {
				label.Deleted = true
				label.DeletedAt = &now
			}
		}
	case "batch_open":
		if record.Batch == nil {
			return fmt.Errorf("missing batch")
		}
		s.batches[record.Batch.BatchID] = newBatch(*record.Batch)
	case "event":
		if record.Event == nil {
			return fmt.Errorf("missing event")
		}
		batch := s.batches[record.Event.BatchID]
		if batch == nil {
			return fmt.Errorf("unknown batch %s", record.Event.BatchID)
		}
		batch.mu.Lock()
		batch.received++
		_, _ = batch.applyLocked(*record.Event)
		batch.mu.Unlock()
	case "snapshot_published":
		snapshot := record.Snapshot
		if snapshot == nil {
			return fmt.Errorf("missing snapshot")
		}
		if err := snapshot.VerifyChecksum(); err != nil {
			return err
		}
		s.snapshots = append(s.snapshots, snapshot)
		s.snapshotByVer[snapshot.Version] = snapshot
		if snapshot.Version >= s.nextSnapshot {
			s.nextSnapshot = snapshot.Version + 1
		}
		if snapshot.Version > s.latestVersion {
			s.latestVersion = snapshot.Version
		}
		if batch := s.batches[snapshot.BatchID]; batch != nil {
			batch.mu.Lock()
			batch.published = snapshot
			batch.samples = nil
			batch.seenEvents = nil
			batch.metrics = nil
			batch.mu.Unlock()
		}
	default:
		// Unknown forward-compatible record types are ignored by this version.
	}
	return nil
}

func writeSnapshotFile(dataDir string, snapshot *Snapshot) error {
	path := snapshotPath(dataDir, snapshot.Version)
	data, err := json.MarshalIndent(snapshot, "", "  ")
	if err != nil {
		return err
	}
	tmpPath := path + ".tmp"
	if err := os.WriteFile(tmpPath, data, 0o444); err != nil {
		return err
	}
	if err := os.Chmod(tmpPath, 0o444); err != nil {
		_ = os.Remove(tmpPath)
		return err
	}
	return os.Rename(tmpPath, path)
}

func joinProblems(problems []string) string {
	result := ""
	for i, problem := range problems {
		if i > 0 {
			result += "; "
		}
		result += problem
	}
	return result
}

func equalStringSlice(left, right []string) bool {
	if len(left) != len(right) {
		return false
	}
	for i := range left {
		if left[i] != right[i] {
			return false
		}
	}
	return true
}

func cloneBatchSpec(spec *BatchSpec) *BatchSpec {
	clone := *spec
	clone.SampleIDs = append([]string(nil), spec.SampleIDs...)
	return &clone
}

// CloneModel returns a copy of a model record.
func (m *ModelVersion) CloneModel() *ModelVersion {
	if m == nil {
		return nil
	}
	clone := *m
	if m.DeletedAt != nil {
		deletedAt := *m.DeletedAt
		clone.DeletedAt = &deletedAt
	}
	return &clone
}

// CloneLabel returns a deep copy of a label record.
func (l *LabelVersion) CloneLabel() *LabelVersion {
	if l == nil {
		return nil
	}
	clone := *l
	clone.Labels = copyStringMap(l.Labels)
	if l.DeletedAt != nil {
		deletedAt := *l.DeletedAt
		clone.DeletedAt = &deletedAt
	}
	return &clone
}
