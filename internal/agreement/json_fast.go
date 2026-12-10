package agreement

import (
	"encoding/json"
	"fmt"
)

type jsonRecordLine struct {
	ID            any `json:"id"`
	SampleID      any `json:"sample_id"`
	PairID        any `json:"pair_id"`
	Sample        any `json:"sample"`
	Key           any `json:"key"`
	UID           any `json:"uid"`
	ObservationID any `json:"observation_id"`

	A            *json.Number `json:"a"`
	X            *json.Number `json:"x"`
	MethodA      *json.Number `json:"method_a"`
	MethodACamel *json.Number `json:"methodA"`
	First        *json.Number `json:"first"`
	Left         *json.Number `json:"left"`
	Reference    *json.Number `json:"reference"`
	Ref          *json.Number `json:"ref"`
	Method1      *json.Number `json:"method1"`
	MeasurementA *json.Number `json:"measurement_a"`

	B            *json.Number `json:"b"`
	Y            *json.Number `json:"y"`
	MethodB      *json.Number `json:"method_b"`
	MethodBCamel *json.Number `json:"methodB"`
	Second       *json.Number `json:"second"`
	Right        *json.Number `json:"right"`
	Test         *json.Number `json:"test"`
	Method2      *json.Number `json:"method2"`
	MeasurementB *json.Number `json:"measurement_b"`

	AUnit         string `json:"a_unit"`
	UnitA         string `json:"unit_a"`
	UnitsA        string `json:"units_a"`
	UnitACamel    string `json:"unitA"`
	Unit1         string `json:"unit1"`
	LeftUnit      string `json:"left_unit"`
	ReferenceUnit string `json:"reference_unit"`

	BUnit      string `json:"b_unit"`
	UnitB      string `json:"unit_b"`
	UnitsB     string `json:"units_b"`
	UnitBCamel string `json:"unitB"`
	Unit2      string `json:"unit2"`
	RightUnit  string `json:"right_unit"`
	TestUnit   string `json:"test_unit"`
}

// RecordFromJSONBytes decodes one common JSON record without building a
// generic map. It supports numeric and quoted numeric coordinates.
func RecordFromJSONBytes(data []byte) (Record, error) {
	var line jsonRecordLine
	if err := json.Unmarshal(data, &line); err != nil {
		return Record{}, fmt.Errorf("decode JSON record: %w", err)
	}

	a, err := firstJSONNumber(
		line.A, line.X, line.MethodA, line.MethodACamel, line.First, line.Left,
		line.Reference, line.Ref, line.Method1, line.MeasurementA,
	)
	if err != nil {
		return Record{}, fmt.Errorf("field A: %w", err)
	}
	b, err := firstJSONNumber(
		line.B, line.Y, line.MethodB, line.MethodBCamel, line.Second, line.Right,
		line.Test, line.Method2, line.MeasurementB,
	)
	if err != nil {
		return Record{}, fmt.Errorf("field B: %w", err)
	}

	return Record{
		ID:    firstJSONAny(line.ID, line.SampleID, line.PairID, line.Sample, line.Key, line.UID, line.ObservationID),
		A:     a,
		B:     b,
		AUnit: firstNonEmptyString(line.AUnit, line.UnitA, line.UnitsA, line.UnitACamel, line.Unit1, line.LeftUnit, line.ReferenceUnit),
		BUnit: firstNonEmptyString(line.BUnit, line.UnitB, line.UnitsB, line.UnitBCamel, line.Unit2, line.RightUnit, line.TestUnit),
	}, nil
}

func handleJSONRaw(raw json.RawMessage, handle RecordHandler) error {
	record, err := RecordFromCanonicalJSONBytes(raw)
	if err != nil {
		return err
	}

	// The small fast path only recognizes canonical field names. Aliases and
	// unusual numeric encodings use the broader compatible decoder.
	if record.A == nil && record.B == nil {
		fullRecord, err := RecordFromJSONBytes(raw)
		if err != nil {
			return err
		}
		record = fullRecord
	}

	// Envelopes contain nested rows rather than top-level coordinates. The
	// extra envelope decode is limited to objects without both coordinates.
	if record.A == nil && record.B == nil {
		handled, err := handleJSONEnvelope(raw, handle)
		if err != nil || handled {
			return err
		}
	}
	return handle(record)
}

type canonicalJSONRecord struct {
	ID    any          `json:"id"`
	A     *json.Number `json:"a"`
	B     *json.Number `json:"b"`
	AUnit string       `json:"a_unit"`
	BUnit string       `json:"b_unit"`
}

// RecordFromCanonicalJSONBytes is the low-overhead path for the documented
// canonical JSONL schema.
func RecordFromCanonicalJSONBytes(data []byte) (Record, error) {
	var line canonicalJSONRecord
	if err := json.Unmarshal(data, &line); err != nil {
		return Record{}, fmt.Errorf("decode canonical JSON record: %w", err)
	}
	a, err := firstJSONNumber(line.A)
	if err != nil {
		return Record{}, fmt.Errorf("field A: %w", err)
	}
	b, err := firstJSONNumber(line.B)
	if err != nil {
		return Record{}, fmt.Errorf("field B: %w", err)
	}
	return Record{
		ID:    firstJSONAny(line.ID),
		A:     a,
		B:     b,
		AUnit: line.AUnit,
		BUnit: line.BUnit,
	}, nil
}

func handleJSONEnvelope(raw json.RawMessage, handle RecordHandler) (bool, error) {
	var envelope struct {
		Records      []json.RawMessage `json:"records"`
		Data         []json.RawMessage `json:"data"`
		Rows         []json.RawMessage `json:"rows"`
		Items        []json.RawMessage `json:"items"`
		Observations []json.RawMessage `json:"observations"`
		Samples      []json.RawMessage `json:"samples"`
	}
	if err := json.Unmarshal(raw, &envelope); err == nil {
		containers := [][]json.RawMessage{
			envelope.Records, envelope.Data, envelope.Rows, envelope.Items,
			envelope.Observations, envelope.Samples,
		}
		for _, container := range containers {
			for _, item := range container {
				record, err := RecordFromJSONBytes(item)
				if err != nil {
					return true, err
				}
				if err := handle(record); err != nil {
					return true, err
				}
			}
		}
		if hasJSONContainer(envelope.Records, envelope.Data, envelope.Rows, envelope.Items, envelope.Observations, envelope.Samples) {
			return true, nil
		}
	}
	return false, nil
}

func hasJSONContainer(containers ...[]json.RawMessage) bool {
	for _, container := range containers {
		if len(container) > 0 {
			return true
		}
	}
	return false
}

func firstJSONNumber(values ...*json.Number) (*float64, error) {
	for _, value := range values {
		if value == nil || value.String() == "" {
			continue
		}
		parsed, err := value.Float64()
		if err != nil {
			return nil, err
		}
		return &parsed, nil
	}
	return nil, nil
}

func firstJSONAny(values ...any) string {
	for _, value := range values {
		if value == nil {
			continue
		}
		return fmt.Sprint(value)
	}
	return ""
}

func firstNonEmptyString(values ...string) string {
	for _, value := range values {
		if value != "" {
			return value
		}
	}
	return ""
}
