package snapshot

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"sort"
	"strings"
	"time"
)

var (
	ErrNotFound           = errors.New("snapshot: resource not found")
	ErrConflict           = errors.New("snapshot: version conflict")
	ErrImmutable          = errors.New("snapshot is immutable")
	ErrInvalidArgument    = errors.New("snapshot: invalid argument")
	ErrModelMismatch      = errors.New("snapshot: event model version does not match frozen batch")
	ErrLabelMismatch      = errors.New("snapshot: event label version does not match frozen batch")
	ErrUnknownSample      = errors.New("snapshot: sample is not in frozen sample set")
	ErrIncompleteBatch    = errors.New("snapshot: frozen batch is missing predictions or labels")
	ErrBatchFrozen        = errors.New("snapshot: batch is already frozen and published")
	ErrStaleSequence      = errors.New("snapshot: event sequence is older than the applied fence")
	ErrSequenceConflict   = errors.New("snapshot: duplicate sequence with a different event")
	ErrVersionDeleted     = errors.New("snapshot: model or label version is deleted")
	ErrDuplicateVersion   = errors.New("snapshot: version identifier already exists with different content")
	ErrInvalidChecksum    = errors.New("snapshot: checksum verification failed")
	ErrReservedMetricName = errors.New("snapshot: metric name is reserved")
)

// EventKind identifies the kind of high-throughput observation.
type EventKind string

const (
	EventPrediction  EventKind = "prediction"
	EventLabel       EventKind = "label"
	EventObservation EventKind = "observation"
	EventMetric      EventKind = "metric"
)

// ModelVersion is an immutable model release identity. A batch is pinned to one
// model version for its entire life.
type ModelVersion struct {
	ID        string     `json:"id"`
	Digest    string     `json:"digest,omitempty"`
	Sequence  uint64     `json:"sequence"`
	CreatedAt time.Time  `json:"created_at"`
	Deleted   bool       `json:"deleted"`
	DeletedAt *time.Time `json:"deleted_at,omitempty"`
}

// LabelVersion is an immutable ground-truth label set. New late labels produce
// a new label version rather than mutating an existing one.
type LabelVersion struct {
	ID        string            `json:"id"`
	Labels    map[string]string `json:"labels"`
	Digest    string            `json:"digest"`
	Sequence  uint64            `json:"sequence"`
	CreatedAt time.Time         `json:"created_at"`
	Deleted   bool              `json:"deleted"`
	DeletedAt *time.Time        `json:"deleted_at,omitempty"`
}

// SampleSet is the frozen membership and identity of a batch's sample set.
type SampleSet struct {
	IDs    []string `json:"ids"`
	Count  int      `json:"count"`
	SHA256 string   `json:"sha256"`
}

// MetricValue is one deterministic metric value in a snapshot.
type MetricValue struct {
	Kind  string  `json:"kind"`
	Value float64 `json:"value"`
	Count int64   `json:"count,omitempty"`
}

// RollbackInfo records that a new append-only snapshot intentionally evaluates
// an older model release. It never changes or replaces an earlier snapshot.
type RollbackInfo struct {
	FromSnapshotVersion uint64    `json:"from_snapshot_version,omitempty"`
	ModelVersionID      string    `json:"model_version_id"`
	Reason              string    `json:"reason,omitempty"`
	CreatedAt           time.Time `json:"created_at"`
}

// Snapshot is the immutable published result of one frozen batch.
type Snapshot struct {
	Version        uint64                 `json:"snapshot_version"`
	EvaluationID   string                 `json:"evaluation_id"`
	BatchID        string                 `json:"batch_id"`
	ModelVersionID string                 `json:"model_version_id"`
	LabelVersionID string                 `json:"label_version_id"`
	ModelDigest    string                 `json:"model_digest,omitempty"`
	LabelDigest    string                 `json:"label_digest"`
	SampleSet      SampleSet              `json:"sample_set"`
	Metrics        map[string]MetricValue `json:"metrics"`
	EventCount     int64                  `json:"event_count"`
	AppliedCount   int64                  `json:"applied_event_count"`
	DuplicateCount int64                  `json:"duplicate_count"`
	StaleCount     int64                  `json:"stale_count"`
	PublishedAt    time.Time              `json:"published_at"`
	Rollback       *RollbackInfo          `json:"rollback,omitempty"`
	Checksum       string                 `json:"checksum"`
}

// Clone returns a deep copy so callers cannot mutate stored snapshot state.
func (s *Snapshot) Clone() *Snapshot {
	if s == nil {
		return nil
	}
	clone := *s
	clone.SampleSet.IDs = append([]string(nil), s.SampleSet.IDs...)
	clone.Metrics = make(map[string]MetricValue, len(s.Metrics))
	for name, value := range s.Metrics {
		clone.Metrics[name] = value
	}
	if s.Rollback != nil {
		rollback := *s.Rollback
		clone.Rollback = &rollback
	}
	return &clone
}

// ChecksumOf returns the SHA-256 checksum over the snapshot content excluding
// the checksum field itself.
func ChecksumOf(snapshot *Snapshot) string {
	clean := *snapshot
	clean.Checksum = ""
	data, err := json.Marshal(clean)
	if err != nil {
		panic(fmt.Sprintf("snapshot: cannot marshal checksum payload: %v", err))
	}
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:])
}

// VerifyChecksum checks the snapshot's content checksum.
func (s *Snapshot) VerifyChecksum() error {
	if s == nil {
		return ErrNotFound
	}
	expected := ChecksumOf(s)
	if expected != s.Checksum {
		return fmt.Errorf("%w: expected %s, got %s", ErrInvalidChecksum, expected, s.Checksum)
	}
	return nil
}

// Event is one streaming observation. EventID provides idempotency. Seq is a
// monotonic fence for one batch and prevents older delivery order from
// replacing newer state.
type Event struct {
	EventID        string    `json:"event_id"`
	BatchID        string    `json:"batch_id"`
	Seq            uint64    `json:"seq,omitempty"`
	Kind           EventKind `json:"kind"`
	ModelVersionID string    `json:"model_version_id,omitempty"`
	LabelVersionID string    `json:"label_version_id,omitempty"`
	SampleID       string    `json:"sample_id,omitempty"`
	Prediction     string    `json:"prediction,omitempty"`
	Label          string    `json:"label,omitempty"`
	Score          float64   `json:"score,omitempty"`
	Metric         string    `json:"metric,omitempty"`
	Op             string    `json:"op,omitempty"`
	Value          float64   `json:"value,omitempty"`
	EventTime      time.Time `json:"event_time,omitempty"`
}

// Receipt describes the result of applying one event.
type Receipt struct {
	EventID   string `json:"event_id"`
	BatchID   string `json:"batch_id"`
	Applied   bool   `json:"applied"`
	Duplicate bool   `json:"duplicate"`
	Stale     bool   `json:"stale"`
	Sequence  uint64 `json:"sequence"`
}

// EventError records a rejected event inside a batch.
type EventError struct {
	Index   int    `json:"index"`
	EventID string `json:"event_id"`
	// Err is the underlying sentinel or state error. It is not serialized
	// directly because error values do not have a stable JSON shape.
	Err     error  `json:"-"`
	Message string `json:"error"`
}

func (e EventError) Error() string {
	if e.Err != nil {
		return e.Err.Error()
	}
	return e.Message
}

func (e EventError) Unwrap() error {
	return e.Err
}

// BatchReport summarizes a batch ingestion call.
type BatchReport struct {
	BatchID    string       `json:"batch_id"`
	Received   int          `json:"received"`
	Applied    int          `json:"applied"`
	Duplicates int          `json:"duplicates"`
	Stale      int          `json:"stale"`
	Errors     []EventError `json:"errors,omitempty"`
}

// BatchSpec is the immutable identity and sample membership of a batch.
type BatchSpec struct {
	BatchID        string    `json:"batch_id"`
	EvaluationID   string    `json:"evaluation_id"`
	ModelVersionID string    `json:"model_version_id"`
	LabelVersionID string    `json:"label_version_id,omitempty"`
	SampleIDs      []string  `json:"sample_ids"`
	SampleDigest   string    `json:"sample_digest"`
	CreatedAt      time.Time `json:"created_at"`
}

// OpenBatchOptions creates a pinned evaluation batch.
type OpenBatchOptions struct {
	BatchID        string
	EvaluationID   string
	ModelVersionID string
	LabelVersionID string
	SampleIDs      []string
	CreatedAt      time.Time
}

// PublishOptions controls publication of a frozen batch.
type PublishOptions struct {
	LabelVersionID  string
	ExpectedLatest  uint64
	AllowIncomplete bool
	Rollback        *RollbackInfo
	PublishedAt     time.Time
}

// StoreStats reports active and retained version state.
type StoreStats struct {
	Models          int    `json:"models"`
	LabelVersions   int    `json:"label_versions"`
	Batches         int    `json:"batches"`
	Snapshots       int    `json:"snapshots"`
	LatestVersion   uint64 `json:"latest_snapshot_version"`
	AppliedEvents   int64  `json:"applied_events"`
	DuplicateEvents int64  `json:"duplicate_events"`
	StaleEvents     int64  `json:"stale_events"`
}

func canonicalDigest(value any) string {
	data, err := json.Marshal(value)
	if err != nil {
		panic(fmt.Sprintf("snapshot: cannot canonicalize %T: %v", value, err))
	}
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:])
}

func sampleSetDigest(sampleIDs []string) string {
	var builder strings.Builder
	fmt.Fprintf(&builder, "count=%d\n", len(sampleIDs))
	for _, sampleID := range sampleIDs {
		fmt.Fprintf(&builder, "%d:%s\n", len(sampleID), sampleID)
	}
	sum := sha256.Sum256([]byte(builder.String()))
	return hex.EncodeToString(sum[:])
}

func copyStringMap(input map[string]string) map[string]string {
	if input == nil {
		return nil
	}
	output := make(map[string]string, len(input))
	for key, value := range input {
		output[key] = value
	}
	return output
}

func sortedKeys[V any](input map[string]V) []string {
	keys := make([]string, 0, len(input))
	for key := range input {
		keys = append(keys, key)
	}
	sort.Strings(keys)
	return keys
}

func validateIdentifier(value, field string) error {
	if strings.TrimSpace(value) == "" {
		return fmt.Errorf("%w: %s is required", ErrInvalidArgument, field)
	}
	if strings.ContainsAny(value, "\n\r\x00") {
		return fmt.Errorf("%w: %s contains control characters", ErrInvalidArgument, field)
	}
	return nil
}
