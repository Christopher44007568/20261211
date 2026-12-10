package agreement

import (
	"bufio"
	"encoding/csv"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"strconv"
	"strings"
	"unicode"
)

// RecordHandler receives each parsed input record.
type RecordHandler func(Record) error

// ParseReader dispatches JSONL/JSON or CSV/TSV input.
func ParseReader(reader io.Reader, format string, delimiter rune, handle RecordHandler) error {
	switch normalizeFormat(format) {
	case "json":
		return ParseJSON(reader, handle)
	case "csv":
		if delimiter == 0 {
			delimiter = ','
		}
		return ParseCSV(reader, delimiter, handle)
	default:
		return validationError("unsupported input format %q", format)
	}
}

func normalizeFormat(format string) string {
	format = strings.ToLower(strings.TrimSpace(format))
	switch format {
	case "", "jsonl", "ndjson", "jsonlines":
		return "json"
	case "json":
		return "json"
	case "csv":
		return "csv"
	case "tsv":
		return "csv"
	default:
		return format
	}
}

// FormatForPath chooses a parser from a file extension.
func FormatForPath(path, explicit string) (string, rune) {
	if explicit != "" && explicit != "auto" {
		format := normalizeFormat(explicit)
		if format == "csv" && strings.EqualFold(explicit, "tsv") {
			return "csv", '\t'
		}
		return format, 0
	}
	lower := strings.ToLower(path)
	switch {
	case strings.HasSuffix(lower, ".tsv"):
		return "csv", '\t'
	case strings.HasSuffix(lower, ".csv"):
		return "csv", ','
	case strings.HasSuffix(lower, ".json"), strings.HasSuffix(lower, ".jsonl"), strings.HasSuffix(lower, ".ndjson"):
		return "json", 0
	default:
		return "json", 0
	}
}

// ParseJSON parses JSON Lines or a single top-level JSON array.
func ParseJSON(reader io.Reader, handle RecordHandler) error {
	buffered := bufio.NewReader(reader)
	first, err := readFirstNonSpaceByte(buffered)
	if err != nil {
		if errors.Is(err, io.EOF) {
			return nil
		}
		return err
	}

	if first == '[' {
		decoder := json.NewDecoder(buffered)
		var rows []json.RawMessage
		if err := decoder.Decode(&rows); err != nil {
			return fmt.Errorf("decode JSON array: %w", err)
		}
		for _, row := range rows {
			if err := handleJSONRaw(row, handle); err != nil {
				return err
			}
		}
		return nil
	}

	if err := buffered.UnreadByte(); err != nil {
		return err
	}

	decoder := json.NewDecoder(buffered)
	for {
		var raw json.RawMessage
		if err := decoder.Decode(&raw); err != nil {
			if errors.Is(err, io.EOF) {
				return nil
			}
			return fmt.Errorf("decode JSONL record: %w", err)
		}
		if err := handleJSONRaw(raw, handle); err != nil {
			return err
		}
	}
}

func readFirstNonSpaceByte(reader *bufio.Reader) (byte, error) {
	for {
		value, err := reader.ReadByte()
		if err != nil {
			return 0, err
		}
		if !unicode.IsSpace(rune(value)) {
			return value, nil
		}
	}
}

func handleJSONObject(raw map[string]any, handle RecordHandler) error {
	for _, key := range []string{"records", "data", "rows", "items", "observations", "samples"} {
		value, ok := raw[key]
		if !ok || value == nil {
			continue
		}
		rows, ok := value.([]any)
		if !ok {
			continue
		}
		for _, item := range rows {
			row, ok := item.(map[string]any)
			if !ok {
				return validationError("envelope field %q contains a non-object row", key)
			}
			record, err := RecordFromMap(row)
			if err != nil {
				return err
			}
			if err := handle(record); err != nil {
				return err
			}
		}
		return nil
	}

	record, err := RecordFromMap(raw)
	if err != nil {
		return err
	}
	return handle(record)
}

// RecordFromMap converts a flexible JSON object into a Record.
func RecordFromMap(raw map[string]any) (Record, error) {
	source := raw
	if nested, ok := raw["pair"].(map[string]any); ok {
		source = nested
	}

	normalized := make(map[string]any, len(source))
	for key, value := range source {
		normalized[canonicalHeaderKey(key)] = value
	}

	record := Record{
		ID:    mapString(normalized, "id", "sample_id", "pair_id", "sample", "key", "uid", "observation_id"),
		AUnit: mapString(normalized, "a_unit", "unit_a", "units_a", "unitA", "unit1", "left_unit", "reference_unit"),
		BUnit: mapString(normalized, "b_unit", "unit_b", "units_b", "unitB", "unit2", "right_unit", "test_unit"),
	}

	a, err := mapFloat(normalized, "a", "x", "method_a", "methoda", "first", "left", "reference", "ref", "method1", "measurement_a")
	if err != nil {
		return Record{}, fmt.Errorf("field A: %w", err)
	}
	b, err := mapFloat(normalized, "b", "y", "method_b", "methodb", "second", "right", "test", "method2", "measurement_b")
	if err != nil {
		return Record{}, fmt.Errorf("field B: %w", err)
	}
	record.A = a
	record.B = b
	return record, nil
}

// ParseCSV parses a header-bearing CSV or TSV file.
func ParseCSV(reader io.Reader, delimiter rune, handle RecordHandler) error {
	csvReader := csv.NewReader(reader)
	csvReader.Comma = delimiter
	csvReader.TrimLeadingSpace = true
	csvReader.FieldsPerRecord = -1

	rows, err := csvReader.ReadAll()
	if err != nil {
		return fmt.Errorf("decode CSV: %w", err)
	}
	if len(rows) == 0 {
		return nil
	}

	header := rows[0]
	if len(header) > 0 {
		header[0] = strings.TrimPrefix(header[0], "\ufeff")
	}
	indexByCanonical := make(map[string]int, len(header))
	for i, name := range header {
		indexByCanonical[canonicalHeaderKey(name)] = i
	}

	_, hasA := lookupHeaderIndex(indexByCanonical, "a", "x", "method_a", "methoda", "first", "left", "reference", "ref", "method1", "measurement_a")
	_, hasB := lookupHeaderIndex(indexByCanonical, "b", "y", "method_b", "methodb", "second", "right", "test", "method2", "measurement_b")
	if !hasA || !hasB {
		return validationError("CSV header must contain both method A and method B columns")
	}

	for rowNumber, row := range rows[1:] {
		record := Record{
			ID:    csvCell(row, indexByCanonical, "id", "sample_id", "pair_id", "sample", "key", "uid", "observation_id"),
			AUnit: csvCell(row, indexByCanonical, "a_unit", "unit_a", "units_a", "unitA", "unit1", "left_unit", "reference_unit"),
			BUnit: csvCell(row, indexByCanonical, "b_unit", "unit_b", "units_b", "unitB", "unit2", "right_unit", "test_unit"),
		}

		aText := csvCell(row, indexByCanonical, "a", "x", "method_a", "methoda", "first", "left", "reference", "ref", "method1", "measurement_a")
		bText := csvCell(row, indexByCanonical, "b", "y", "method_b", "methodb", "second", "right", "test", "method2", "measurement_b")
		if strings.TrimSpace(aText) != "" {
			value, err := strconv.ParseFloat(strings.TrimSpace(aText), 64)
			if err != nil {
				return validationError("CSV row %d: invalid A value %q", rowNumber+2, aText)
			}
			record.A = &value
		}
		if strings.TrimSpace(bText) != "" {
			value, err := strconv.ParseFloat(strings.TrimSpace(bText), 64)
			if err != nil {
				return validationError("CSV row %d: invalid B value %q", rowNumber+2, bText)
			}
			record.B = &value
		}
		if err := handle(record); err != nil {
			return err
		}
	}
	return nil
}

func canonicalHeaderKey(value string) string {
	value = strings.ToLower(strings.TrimSpace(value))
	var builder strings.Builder
	for _, r := range value {
		switch r {
		case '_', '-', ' ', '.', '\t':
			continue
		default:
			builder.WriteRune(r)
		}
	}
	return builder.String()
}

func lookupHeaderIndex(indexes map[string]int, names ...string) (int, bool) {
	for _, name := range names {
		if index, ok := indexes[canonicalHeaderKey(name)]; ok {
			return index, true
		}
	}
	return -1, false
}

func csvCell(row []string, indexes map[string]int, names ...string) string {
	index, ok := lookupHeaderIndex(indexes, names...)
	if !ok || index < 0 || index >= len(row) {
		return ""
	}
	return strings.TrimSpace(row[index])
}

func mapString(values map[string]any, keys ...string) string {
	for _, key := range keys {
		value, ok := values[canonicalHeaderKey(key)]
		if !ok || value == nil {
			continue
		}
		switch typed := value.(type) {
		case string:
			return strings.TrimSpace(typed)
		case json.Number:
			return typed.String()
		case float64:
			return strconv.FormatFloat(typed, 'g', -1, 64)
		case int:
			return strconv.Itoa(typed)
		case int64:
			return strconv.FormatInt(typed, 10)
		case bool:
			return strconv.FormatBool(typed)
		default:
			return fmt.Sprint(typed)
		}
	}
	return ""
}

func mapFloat(values map[string]any, keys ...string) (*float64, error) {
	for _, key := range keys {
		value, ok := values[canonicalHeaderKey(key)]
		if !ok {
			continue
		}
		if value == nil {
			return nil, nil
		}
		switch typed := value.(type) {
		case float64:
			return &typed, nil
		case json.Number:
			parsed, err := typed.Float64()
			if err != nil {
				return nil, err
			}
			return &parsed, nil
		case string:
			parsed, err := strconv.ParseFloat(strings.TrimSpace(typed), 64)
			if err != nil {
				return nil, err
			}
			return &parsed, nil
		case int:
			parsed := float64(typed)
			return &parsed, nil
		case int64:
			parsed := float64(typed)
			return &parsed, nil
		default:
			return nil, validationError("unsupported numeric type %T", value)
		}
	}
	return nil, nil
}
