package agreement

import (
	"fmt"
	"math"
	"sync"
)

type pairState struct {
	id         string
	a          float64
	b          float64
	difference float64
}

// Evaluator is an order-independent streaming consistency assessor.
//
// A single Evaluator can receive arbitrary shards and row orders. Independent
// shard Evaluators can also be combined with Merge. The retained state is the
// deduplicated canonical pair index; raw shard bytes and arrival order are not
// retained.
type Evaluator struct {
	mu            sync.Mutex
	cfg           Config
	converter     *UnitConverter
	byID          map[string]*pairState
	byContent     map[[2]uint64]*pairState
	differenceSet map[float64]struct{}

	inputRecords          int64
	missingOneSided       int64
	duplicateObservations int64
}

// NewEvaluator creates a streaming assessor with the supplied configuration.
func NewEvaluator(cfg Config) *Evaluator {
	cfg = cfg.withDefaults()
	return &Evaluator{
		cfg:           cfg,
		converter:     newUnitConverter(cfg),
		byID:          make(map[string]*pairState),
		byContent:     make(map[[2]uint64]*pairState),
		differenceSet: make(map[float64]struct{}),
	}
}

// AddRecord accepts one parsed record. Nil coordinates count as one-sided
// missing observations and are excluded from pairing without zero filling.
func (e *Evaluator) AddRecord(record Record) error {
	e.mu.Lock()
	defer e.mu.Unlock()

	e.inputRecords++
	if record.A == nil || record.B == nil {
		e.missingOneSided++
		return nil
	}

	pair := Pair{
		ID:    record.ID,
		A:     *record.A,
		B:     *record.B,
		AUnit: record.AUnit,
		BUnit: record.BUnit,
	}
	return e.addPairLocked(pair)
}

// AddPair accepts one complete numeric pair.
func (e *Evaluator) AddPair(pair Pair) error {
	e.mu.Lock()
	defer e.mu.Unlock()

	e.inputRecords++
	return e.addPairLocked(pair)
}

// AddPairs is the batch entry point used by high-throughput callers.
func (e *Evaluator) AddPairs(pairs []Pair) error {
	for i := range pairs {
		if err := e.AddPair(pairs[i]); err != nil {
			return fmt.Errorf("pair %d: %w", i, err)
		}
	}
	return nil
}

func (e *Evaluator) addPairLocked(pair Pair) error {
	if !finiteFloat(pair.A) || !finiteFloat(pair.B) {
		return validationError("pair %q contains a non-finite measurement", pair.ID)
	}

	a, err := e.converter.convert(pair.A, pair.AUnit)
	if err != nil {
		return fmt.Errorf("method A for pair %q: %w", pair.ID, err)
	}
	b, err := e.converter.convert(pair.B, pair.BUnit)
	if err != nil {
		return fmt.Errorf("method B for pair %q: %w", pair.ID, err)
	}
	if !finiteFloat(a) || !finiteFloat(b) {
		return validationError("pair %q converts to a non-finite measurement", pair.ID)
	}

	difference := b - a
	if !finiteFloat(difference) {
		return validationError("pair %q produces a non-finite difference", pair.ID)
	}

	if pair.ID != "" {
		if existing, ok := e.byID[pair.ID]; ok {
			if existing.a == a && existing.b == b && existing.difference == difference {
				e.duplicateObservations++
				return nil
			}
			return validationError(
				"conflicting repeated observation for pair %q: existing A=%g B=%g; new A=%g B=%g",
				pair.ID, existing.a, existing.b, a, b,
			)
		}

		state := &pairState{
			id:         pair.ID,
			a:          a,
			b:          b,
			difference: difference,
		}
		e.byID[pair.ID] = state
		e.differenceSet[difference] = struct{}{}
		return nil
	}

	contentKey := [2]uint64{math.Float64bits(a), math.Float64bits(b)}
	if existing, ok := e.byContent[contentKey]; ok {
		_ = existing
		e.duplicateObservations++
		return nil
	}

	state := &pairState{
		id:         fmt.Sprintf("content:%016x-%016x", contentKey[0], contentKey[1]),
		a:          a,
		b:          b,
		difference: difference,
	}
	e.byContent[contentKey] = state
	e.differenceSet[difference] = struct{}{}
	return nil
}

// Merge combines another evaluator's deduplicated index and counters.
// Overlapping shards and repeated pair deliveries are collapsed by the same
// stable identity/content keys used by Add.
func (e *Evaluator) Merge(other *Evaluator) error {
	if other == nil {
		return nil
	}

	e.mu.Lock()
	defer e.mu.Unlock()
	other.mu.Lock()
	defer other.mu.Unlock()

	e.inputRecords += other.inputRecords
	e.missingOneSided += other.missingOneSided
	e.duplicateObservations += other.duplicateObservations

	for id, state := range other.byID {
		if existing, ok := e.byID[id]; ok {
			if !samePairState(existing, state) {
				return validationError("conflicting repeated observation for pair %q during merge", id)
			}
			e.duplicateObservations++
			continue
		}
		e.byID[id] = state
	}

	for key, state := range other.byContent {
		if existing, ok := e.byContent[key]; ok {
			if !samePairState(existing, state) {
				return validationError("conflicting repeated content pair during merge")
			}
			e.duplicateObservations++
			continue
		}
		e.byContent[key] = state
	}

	for difference := range other.differenceSet {
		e.differenceSet[difference] = struct{}{}
	}

	return nil
}

// Counters returns the current ingestion counters.
func (e *Evaluator) Counters() Counts {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.countersLocked()
}

func (e *Evaluator) countersLocked() Counts {
	return Counts{
		InputRecords:          e.inputRecords,
		MissingOneSided:       e.missingOneSided,
		DuplicateObservations: e.duplicateObservations,
		ValidPairs:            len(e.byID) + len(e.byContent),
	}
}

// Result computes the deterministic agreement report from the retained index.
func (e *Evaluator) Result() Report {
	e.mu.Lock()
	defer e.mu.Unlock()

	states := make([]*pairState, 0, len(e.byID)+len(e.byContent))
	for _, state := range e.byID {
		states = append(states, state)
	}
	for _, state := range e.byContent {
		states = append(states, state)
	}

	return buildReport(e.cfg, e.countersLocked(), len(e.byID), len(e.byContent), states)
}

// Analyze runs the complete one-shot calculation over the supplied pairs.
// It uses the same normalization, deduplication and report construction as the
// streaming path.
func Analyze(pairs []Pair, cfg Config) (Report, error) {
	evaluator := NewEvaluator(cfg)
	if err := evaluator.AddPairs(pairs); err != nil {
		return Report{}, err
	}
	return evaluator.Result(), nil
}

// AnalyzeRecords runs the one-shot calculation over records that may contain
// one-sided missing values.
func AnalyzeRecords(records []Record, cfg Config) (Report, error) {
	evaluator := NewEvaluator(cfg)
	for i := range records {
		if err := evaluator.AddRecord(records[i]); err != nil {
			return Report{}, fmt.Errorf("record %d: %w", i, err)
		}
	}
	return evaluator.Result(), nil
}

func samePairState(left, right *pairState) bool {
	return left.a == right.a && left.b == right.b && left.difference == right.difference
}
