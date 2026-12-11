package snapshot

import (
	"fmt"
	"math"
	"sort"
	"sync"
)

var reservedMetricNames = map[string]struct{}{
	"sample_count": {}, "prediction_count": {}, "label_count": {},
	"matched_count": {}, "correct_count": {}, "accuracy": {},
	"score_sum": {}, "score_count": {}, "mean_score": {},
}

type sampleState struct {
	prediction string
	label      string
	score      float64
	hasPred    bool
	hasLabel   bool
	hasScore   bool
	predSeq    uint64
	labelSeq   uint64
}

type metricAccumulator struct {
	op    string
	sum   float64
	count int64
	min   float64
	max   float64
	last  float64
	has   bool
}

// Batch is one open or published frozen evaluation batch. Its mutex serializes
// updates to the batch's compact aggregate state. Different batches progress
// independently.
type Batch struct {
	spec        BatchSpec
	mu          sync.Mutex
	samples     map[string]*sampleState
	sampleIndex map[string]int
	metrics     map[string]*metricAccumulator
	seenEvents  map[string]struct{}
	maxSeq      uint64

	received   int64
	applied    int64
	duplicates int64
	stale      int64

	published *Snapshot
}

func newBatch(spec BatchSpec) *Batch {
	index := make(map[string]int, len(spec.SampleIDs))
	for i, sampleID := range spec.SampleIDs {
		index[sampleID] = i
	}
	return &Batch{
		spec:        spec,
		samples:     make(map[string]*sampleState, len(spec.SampleIDs)),
		sampleIndex: index,
		metrics:     make(map[string]*metricAccumulator),
		seenEvents:  make(map[string]struct{}),
	}
}

func (b *Batch) applyLocked(event Event) (Receipt, error) {
	receipt := Receipt{EventID: event.EventID, BatchID: b.spec.BatchID, Sequence: event.Seq}
	if b.published != nil {
		return receipt, fmt.Errorf("%w: %s", ErrBatchFrozen, b.spec.BatchID)
	}
	if event.EventID == "" {
		return receipt, fmt.Errorf("%w: event_id is required", ErrInvalidArgument)
	}
	if _, duplicate := b.seenEvents[event.EventID]; duplicate {
		b.duplicates++
		receipt.Duplicate = true
		return receipt, nil
	}

	if event.Seq != 0 {
		if event.Seq < b.maxSeq {
			b.stale++
			receipt.Stale = true
			return receipt, fmt.Errorf("%w: event %s seq %d < fence %d", ErrStaleSequence, event.EventID, event.Seq, b.maxSeq)
		}
		if event.Seq == b.maxSeq && b.maxSeq != 0 {
			return receipt, fmt.Errorf("%w: seq %d reused by %s", ErrSequenceConflict, event.Seq, event.EventID)
		}
		b.maxSeq = event.Seq
	}

	switch event.Kind {
	case EventPrediction, EventObservation:
		if event.SampleID == "" {
			return receipt, fmt.Errorf("%w: sample_id is required", ErrInvalidArgument)
		}
		if _, ok := b.sampleIndex[event.SampleID]; !ok {
			return receipt, fmt.Errorf("%w: %s", ErrUnknownSample, event.SampleID)
		}
		state := b.samples[event.SampleID]
		if state == nil {
			state = &sampleState{}
			b.samples[event.SampleID] = state
		}
		if event.Seq == 0 || event.Seq >= state.predSeq {
			state.prediction = event.Prediction
			state.hasPred = true
			state.score = event.Score
			state.hasScore = true
			state.predSeq = event.Seq
		}
		if event.Kind == EventObservation && event.Label != "" {
			if event.Seq == 0 || event.Seq >= state.labelSeq {
				state.label = event.Label
				state.hasLabel = true
				state.labelSeq = event.Seq
			}
		}
	case EventLabel:
		if event.SampleID == "" {
			return receipt, fmt.Errorf("%w: sample_id is required", ErrInvalidArgument)
		}
		if _, ok := b.sampleIndex[event.SampleID]; !ok {
			return receipt, fmt.Errorf("%w: %s", ErrUnknownSample, event.SampleID)
		}
		state := b.samples[event.SampleID]
		if state == nil {
			state = &sampleState{}
			b.samples[event.SampleID] = state
		}
		if event.Seq == 0 || event.Seq >= state.labelSeq {
			state.label = event.Label
			state.hasLabel = true
			state.labelSeq = event.Seq
		}
	case EventMetric:
		if event.Metric == "" {
			return receipt, fmt.Errorf("%w: metric name is required", ErrInvalidArgument)
		}
		if _, reserved := reservedMetricNames[event.Metric]; reserved {
			return receipt, fmt.Errorf("%w: %s", ErrReservedMetricName, event.Metric)
		}
		accumulator := b.metrics[event.Metric]
		if accumulator == nil {
			accumulator = &metricAccumulator{op: event.Op}
			b.metrics[event.Metric] = accumulator
		}
		if event.Op != "" {
			accumulator.op = event.Op
		}
		switch accumulator.op {
		case "counter":
			accumulator.count += int64(event.Value)
		case "min":
			if !accumulator.has || event.Value < accumulator.min {
				accumulator.min = event.Value
			}
			accumulator.has = true
		case "max":
			if !accumulator.has || event.Value > accumulator.max {
				accumulator.max = event.Value
			}
			accumulator.has = true
		case "gauge", "last":
			accumulator.last = event.Value
			accumulator.has = true
		default: // sum
			accumulator.op = "sum"
			accumulator.sum += event.Value
			accumulator.count++
		}
	default:
		return receipt, fmt.Errorf("%w: unknown event kind %q", ErrInvalidArgument, event.Kind)
	}

	b.seenEvents[event.EventID] = struct{}{}
	b.applied++
	receipt.Applied = true
	return receipt, nil
}

func (b *Batch) currentLabelMap() map[string]string {
	labels := make(map[string]string, len(b.samples))
	for sampleID, state := range b.samples {
		if state.hasLabel {
			labels[sampleID] = state.label
		}
	}
	return labels
}

func (b *Batch) coverageErrors(labels map[string]string) []string {
	var missingPredictions []string
	var missingLabels []string
	for _, sampleID := range b.spec.SampleIDs {
		state := b.samples[sampleID]
		if state == nil || !state.hasPred {
			missingPredictions = append(missingPredictions, sampleID)
		}
		label := labels[sampleID]
		if label == "" {
			missingLabels = append(missingLabels, sampleID)
		}
	}
	var problems []string
	if len(missingPredictions) > 0 {
		problems = append(problems, fmt.Sprintf("%d missing predictions; first=%s", len(missingPredictions), missingPredictions[0]))
	}
	if len(missingLabels) > 0 {
		problems = append(problems, fmt.Sprintf("%d missing labels; first=%s", len(missingLabels), missingLabels[0]))
	}
	return problems
}

type classStats struct {
	support   int64
	predicted int64
	tp        int64
	fp        int64
	fn        int64
}

// computeMetrics derives all snapshot values from compact aggregate/sample
// state. The result is deterministic because class iteration is sorted and
// the sample manifest order is fixed.
func (b *Batch) computeMetrics(labels map[string]string) map[string]MetricValue {
	metrics := make(map[string]MetricValue)
	var predictionCount, labelCount, matchedCount, correctCount int64
	var scoreSum float64
	var scoreCount int64
	classes := make(map[string]*classStats)

	ensureClass := func(name string) *classStats {
		stats := classes[name]
		if stats == nil {
			stats = &classStats{}
			classes[name] = stats
		}
		return stats
	}

	for _, sampleID := range b.spec.SampleIDs {
		state := b.samples[sampleID]
		label := labels[sampleID]
		hasPred := state != nil && state.hasPred
		prediction := ""
		if hasPred {
			prediction = state.prediction
			predictionCount++
		}
		if label != "" {
			labelCount++
			ensureClass(label).support++
		}
		if hasPred {
			ensureClass(prediction).predicted++
		}
		if state != nil && state.hasScore {
			scoreSum += state.score
			scoreCount++
		}
		if hasPred && label != "" {
			matchedCount++
			if prediction == label {
				correctCount++
				ensureClass(prediction).tp++
			} else {
				ensureClass(prediction).fp++
				ensureClass(label).fn++
			}
		}
	}

	metrics["sample_count"] = MetricValue{Kind: "count", Value: float64(len(b.spec.SampleIDs)), Count: int64(len(b.spec.SampleIDs))}
	metrics["prediction_count"] = MetricValue{Kind: "count", Value: float64(predictionCount), Count: predictionCount}
	metrics["label_count"] = MetricValue{Kind: "count", Value: float64(labelCount), Count: labelCount}
	metrics["matched_count"] = MetricValue{Kind: "count", Value: float64(matchedCount), Count: matchedCount}
	metrics["correct_count"] = MetricValue{Kind: "count", Value: float64(correctCount), Count: correctCount}
	if matchedCount > 0 {
		metrics["accuracy"] = MetricValue{Kind: "ratio", Value: float64(correctCount) / float64(matchedCount), Count: matchedCount}
	} else {
		metrics["accuracy"] = MetricValue{Kind: "ratio", Value: 0, Count: 0}
	}
	if scoreCount > 0 {
		metrics["score_sum"] = MetricValue{Kind: "sum", Value: scoreSum, Count: scoreCount}
		metrics["mean_score"] = MetricValue{Kind: "mean", Value: scoreSum / float64(scoreCount), Count: scoreCount}
	}

	for _, className := range sortedKeys(classes) {
		stats := classes[className]
		prefix := "class_" + className + "_"
		metrics[prefix+"support"] = MetricValue{Kind: "count", Value: float64(stats.support), Count: stats.support}
		metrics[prefix+"predicted"] = MetricValue{Kind: "count", Value: float64(stats.predicted), Count: stats.predicted}
		metrics[prefix+"tp"] = MetricValue{Kind: "count", Value: float64(stats.tp), Count: stats.tp}
		metrics[prefix+"fp"] = MetricValue{Kind: "count", Value: float64(stats.fp), Count: stats.fp}
		metrics[prefix+"fn"] = MetricValue{Kind: "count", Value: float64(stats.fn), Count: stats.fn}
		if stats.tp+stats.fp > 0 {
			metrics[prefix+"precision"] = MetricValue{Kind: "ratio", Value: float64(stats.tp) / float64(stats.tp+stats.fp), Count: stats.tp + stats.fp}
		}
		if stats.tp+stats.fn > 0 {
			metrics[prefix+"recall"] = MetricValue{Kind: "ratio", Value: float64(stats.tp) / float64(stats.tp+stats.fn), Count: stats.tp + stats.fn}
		}
		if stats.tp > 0 {
			precision := float64(stats.tp) / float64(stats.tp+stats.fp)
			recall := float64(stats.tp) / float64(stats.tp+stats.fn)
			if precision+recall > 0 {
				metrics[prefix+"f1"] = MetricValue{Kind: "ratio", Value: 2 * precision * recall / (precision + recall), Count: stats.tp}
			}
		}
	}

	for _, name := range sortedKeys(b.metrics) {
		accumulator := b.metrics[name]
		value := accumulator.last
		kind := accumulator.op
		switch accumulator.op {
		case "counter":
			value = float64(accumulator.count)
			kind = "counter"
		case "sum":
			value = accumulator.sum
			kind = "sum"
		case "min":
			value = accumulator.min
		case "max":
			value = accumulator.max
		case "gauge", "last":
			value = accumulator.last
		}
		if math.IsNaN(value) || math.IsInf(value, 0) {
			value = 0
		}
		metrics[name] = MetricValue{Kind: kind, Value: value, Count: accumulator.count}
	}

	return metrics
}

// SortedMetricNames is a small helper for deterministic reports and tests.
func SortedMetricNames(metrics map[string]MetricValue) []string {
	names := sortedKeys(metrics)
	sort.Strings(names)
	return names
}
