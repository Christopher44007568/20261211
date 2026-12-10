package agreement

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"math/rand"
	"reflect"
	"strconv"
	"strings"
	"testing"
)

func floatPointer(value float64) *float64 { return &value }

func TestHandCalculatedBlandAltmanReport(t *testing.T) {
	differences := []float64{1, -0.5, 0.2, 0.1, 0, 0.3, -0.2, 0.4, 0.6, 100}
	pairs := make([]Pair, len(differences))
	for i, difference := range differences {
		pairs[i] = Pair{
			ID: fmt.Sprintf("p%02d", i),
			A:  100,
			B:  100 + difference,
		}
	}

	report, err := Analyze(pairs, DefaultConfig())
	if err != nil {
		t.Fatalf("Analyze returned error: %v", err)
	}

	if report.Counts.ValidPairs != 10 {
		t.Fatalf("valid pairs = %d, want 10", report.Counts.ValidPairs)
	}
	if report.MeanBias == nil || math.Abs(*report.MeanBias-10.19) > 1e-12 {
		t.Fatalf("mean bias = %v, want 10.19", report.MeanBias)
	}
	wantSD := 31.558744165972975
	if report.DifferenceSpread == nil || math.Abs(*report.DifferenceSpread-wantSD) > 1e-12 {
		t.Fatalf("difference SD = %v, want %v", report.DifferenceSpread, wantSD)
	}
	if report.Limits == nil {
		t.Fatal("limits are nil")
	}
	wantLower := -51.66513856530703
	wantUpper := 72.04513856530703
	if math.Abs(report.Limits.Lower-wantLower) > 1e-12 || math.Abs(report.Limits.Upper-wantUpper) > 1e-12 {
		t.Fatalf("limits = [%v, %v], want [%v, %v]", report.Limits.Lower, report.Limits.Upper, wantLower, wantUpper)
	}
	if !reflect.DeepEqual(report.OutlierIDs, []string{"p09"}) {
		t.Fatalf("outlier IDs = %v, want [p09]", report.OutlierIDs)
	}
	if report.Outliers[0].Side != "upper" || report.Outliers[0].Difference != 100 {
		t.Fatalf("unexpected outlier record: %+v", report.Outliers[0])
	}
}

func TestMissingAndDuplicateRecords(t *testing.T) {
	records := []Record{
		{ID: "a", A: floatPointer(1), B: floatPointer(2)},
		{ID: "b", A: floatPointer(2), B: floatPointer(3)},
		{ID: "c", A: floatPointer(3), B: floatPointer(3.5)},
		{ID: "missing-a", A: nil, B: floatPointer(999)},
		{ID: "missing-b", A: floatPointer(1), B: nil},
		{ID: "a", A: floatPointer(1), B: floatPointer(2)},
	}

	report, err := AnalyzeRecords(records, DefaultConfig())
	if err != nil {
		t.Fatalf("AnalyzeRecords returned error: %v", err)
	}

	if report.Counts.InputRecords != 6 {
		t.Errorf("input records = %d, want 6", report.Counts.InputRecords)
	}
	if report.Counts.MissingOneSided != 2 {
		t.Errorf("missing = %d, want 2", report.Counts.MissingOneSided)
	}
	if report.Counts.DuplicateObservations != 1 {
		t.Errorf("duplicates = %d, want 1", report.Counts.DuplicateObservations)
	}
	if report.Counts.ValidPairs != 3 {
		t.Errorf("valid pairs = %d, want 3", report.Counts.ValidPairs)
	}

	expected, err := Analyze([]Pair{
		{ID: "a", A: 1, B: 2},
		{ID: "b", A: 2, B: 3},
		{ID: "c", A: 3, B: 3.5},
	}, DefaultConfig())
	if err != nil {
		t.Fatal(err)
	}
	if *report.MeanBias != *expected.MeanBias || *report.DifferenceSpread != *expected.DifferenceSpread {
		t.Fatalf("missing/duplicate report does not match unique complete pairs: %+v vs %+v", report, expected)
	}
}

func TestShardPermutationAndMergeIsEquivalent(t *testing.T) {
	rng := rand.New(rand.NewSource(50033))
	base := make([]Record, 0, 240)
	for i := 0; i < 240; i++ {
		a := 100 + rng.NormFloat64()*5
		difference := rng.NormFloat64()
		switch i {
		case 17:
			difference = 100
		case 83:
			difference = -100
		case 190:
			difference = 100
		}
		b := a + difference
		base = append(base, Record{
			ID: fmt.Sprintf("s%04d", i),
			A:  &a,
			B:  &b,
		})
	}

	all := append([]Record{}, base...)
	for _, index := range []int{0, 10, 100, 190} {
		original := base[index]
		a, b := *original.A, *original.B
		all = append(all, Record{ID: original.ID, A: &a, B: &b})
	}

	shuffled := append([]Record{}, all...)
	rng.Shuffle(len(shuffled), func(i, j int) {
		shuffled[i], shuffled[j] = shuffled[j], shuffled[i]
	})

	single := NewEvaluator(DefaultConfig())
	for _, record := range shuffled {
		if err := single.AddRecord(record); err != nil {
			t.Fatal(err)
		}
	}
	singleReport := single.Result()

	shardCount := 5
	shards := make([][]Record, 0, shardCount)
	shardSize := (len(shuffled) + shardCount - 1) / shardCount
	for start := 0; start < len(shuffled); start += shardSize {
		end := start + shardSize
		if end > len(shuffled) {
			end = len(shuffled)
		}
		shards = append(shards, append([]Record{}, shuffled[start:end]...))
	}

	merged := NewEvaluator(DefaultConfig())
	for shardIndex, shard := range shards {
		shardEvaluator := NewEvaluator(DefaultConfig())
		for _, record := range shard {
			if err := shardEvaluator.AddRecord(record); err != nil {
				t.Fatalf("shard %d: %v", shardIndex, err)
			}
		}
		if err := merged.Merge(shardEvaluator); err != nil {
			t.Fatalf("merge shard %d: %v", shardIndex, err)
		}
	}
	mergedReport := merged.Result()

	singleJSON, err := json.Marshal(singleReport)
	if err != nil {
		t.Fatal(err)
	}
	mergedJSON, err := json.Marshal(mergedReport)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(singleJSON, mergedJSON) {
		t.Fatalf("merged shard report differs from one evaluator:\nsingle=%s\nmerged=%s", singleJSON, mergedJSON)
	}

	for _, wanted := range []string{"s0017", "s0083", "s0190"} {
		found := false
		for _, id := range mergedReport.OutlierIDs {
			if id == wanted {
				found = true
				break
			}
		}
		if !found {
			t.Fatalf("extreme sample %s was removed or missed; outliers=%v", wanted, mergedReport.OutlierIDs)
		}
	}
}

func TestUnitConversionAndPositiveScale(t *testing.T) {
	pairs := []Pair{
		{ID: "u0", A: 1, B: 1.05},
		{ID: "u1", A: 2, B: 2.10},
		{ID: "u2", A: 3, B: 2.95},
		{ID: "u3", A: 4, B: 4.02},
		{ID: "u4", A: 5, B: 5.01},
		{ID: "u5", A: 6, B: 6.03},
		{ID: "u6", A: 7, B: 6.98},
		{ID: "u7", A: 8, B: 8.04},
		{ID: "u8", A: 9, B: 9.06},
		{ID: "u9", A: 10, B: 130},
	}
	base, err := Analyze(pairs, DefaultConfig())
	if err != nil {
		t.Fatal(err)
	}

	centimetres := make([]Pair, len(pairs))
	for i, pair := range pairs {
		centimetres[i] = Pair{
			ID:    pair.ID,
			A:     pair.A * 100,
			B:     pair.B * 100,
			AUnit: "cm",
			BUnit: "cm",
		}
	}
	converted, err := Analyze(centimetres, DefaultConfig())
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(base.OutlierIDs, converted.OutlierIDs) {
		t.Fatalf("unit conversion changed outliers: base=%v converted=%v", base.OutlierIDs, converted.OutlierIDs)
	}
	if math.Abs(*converted.MeanBias-*base.MeanBias) > 1e-12 {
		t.Fatalf("converted mean %v differs from base %v", *converted.MeanBias, *base.MeanBias)
	}
	if math.Abs(*converted.DifferenceSpread-*base.DifferenceSpread) > 1e-12 {
		t.Fatalf("converted SD %v differs from base %v", *converted.DifferenceSpread, *base.DifferenceSpread)
	}

	scaled := make([]Pair, len(pairs))
	for i, pair := range pairs {
		scaled[i] = Pair{ID: pair.ID, A: pair.A * 100, B: pair.B * 100}
	}
	scaledReport, err := Analyze(scaled, DefaultConfig())
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(base.OutlierIDs, scaledReport.OutlierIDs) {
		t.Fatalf("scale changed outliers: base=%v scaled=%v", base.OutlierIDs, scaledReport.OutlierIDs)
	}
	const scale = 100.0
	if math.Abs(*scaledReport.MeanBias-scale**base.MeanBias) > 1e-10 {
		t.Fatalf("scaled mean %v not %v", *scaledReport.MeanBias, scale**base.MeanBias)
	}
	if math.Abs(*scaledReport.DifferenceSpread-scale**base.DifferenceSpread) > 1e-10 {
		t.Fatalf("scaled SD %v not %v", *scaledReport.DifferenceSpread, scale**base.DifferenceSpread)
	}
	if math.Abs(scaledReport.Limits.Lower-scale*base.Limits.Lower) > 1e-9 {
		t.Fatalf("scaled lower limit %v not %v", scaledReport.Limits.Lower, scale*base.Limits.Lower)
	}
	if math.Abs(scaledReport.Limits.Upper-scale*base.Limits.Upper) > 1e-9 {
		t.Fatalf("scaled upper limit %v not %v", scaledReport.Limits.Upper, scale*base.Limits.Upper)
	}
}

func TestContentDeduplicationAndConflicts(t *testing.T) {
	evaluator := NewEvaluator(DefaultConfig())
	if err := evaluator.AddPair(Pair{A: 1, B: 2}); err != nil {
		t.Fatal(err)
	}
	if err := evaluator.AddPair(Pair{A: 1, B: 2}); err != nil {
		t.Fatal(err)
	}
	report := evaluator.Result()
	if report.Counts.ValidPairs != 1 || report.Counts.DuplicateObservations != 1 {
		t.Fatalf("content dedup counts = %+v", report.Counts)
	}

	named := NewEvaluator(DefaultConfig())
	if err := named.AddPair(Pair{ID: "x", A: 1, B: 2}); err != nil {
		t.Fatal(err)
	}
	err := named.AddPair(Pair{ID: "x", A: 1.5, B: 2})
	if err == nil || !strings.Contains(err.Error(), "conflicting repeated") {
		t.Fatalf("conflicting duplicate error = %v, want conflict", err)
	}
}

func TestUnknownUnitsAndEmptySmallStates(t *testing.T) {
	_, err := Analyze([]Pair{{ID: "u", A: 1, B: 2, AUnit: "furlong", BUnit: "furlong"}}, DefaultConfig())
	if err == nil || !strings.Contains(err.Error(), "unknown unit") {
		t.Fatalf("unknown unit error = %v", err)
	}

	cfg := DefaultConfig()
	cfg.AllowUnknownUnits = true
	report, err := Analyze([]Pair{{ID: "u", A: 1, B: 2, AUnit: "device", BUnit: "device"}}, cfg)
	if err != nil {
		t.Fatal(err)
	}
	if report.Counts.ValidPairs != 1 || report.MeanBias == nil || report.Limits != nil {
		t.Fatalf("single-pair report = %+v", report)
	}

	empty, err := Analyze(nil, DefaultConfig())
	if err != nil {
		t.Fatal(err)
	}
	if empty.Status != "empty" || empty.MeanBias != nil || len(empty.OutlierIDs) != 0 {
		t.Fatalf("empty report = %+v", empty)
	}
}

func TestJSONAndCSVParserAliases(t *testing.T) {
	jsonInput := `{"sample_id":"j1","method_a":10,"method_b":12,"unit_a":"cm","unit_b":"cm"}
{"records":[{"id":"j2","x":1,"y":2}]}
`
	evaluator := NewEvaluator(DefaultConfig())
	if err := ParseJSON(strings.NewReader(jsonInput), evaluator.AddRecord); err != nil {
		t.Fatal(err)
	}
	report := evaluator.Result()
	if report.Counts.ValidPairs != 2 || report.Counts.MissingOneSided != 0 {
		t.Fatalf("JSON parse counts = %+v", report.Counts)
	}
	if report.OutlierCount != 0 {
		t.Fatalf("unexpected outliers: %v", report.OutlierIDs)
	}

	csvInput := "id,a,b,unit_a,unit_b\nc1,100,101,mm,mm\nc2,,102,mm,mm\nc3,100,,mm,mm\n"
	csvEvaluator := NewEvaluator(DefaultConfig())
	if err := ParseCSV(strings.NewReader(csvInput), ',', csvEvaluator.AddRecord); err != nil {
		t.Fatal(err)
	}
	csvReport := csvEvaluator.Result()
	if csvReport.Counts.ValidPairs != 1 || csvReport.Counts.MissingOneSided != 2 {
		t.Fatalf("CSV parse counts = %+v", csvReport.Counts)
	}
}

func TestTemperatureAffineConversion(t *testing.T) {
	converter := newUnitConverter(DefaultConfig())
	cases := []struct {
		value float64
		unit  string
		want  float64
	}{
		{32, "F", 0},
		{212, "°F", 100},
		{98.6, "fahrenheit", 37},
		{0, "°C", 0},
		{273.15, "K", 0},
	}
	for _, tc := range cases {
		got, err := converter.convert(tc.value, tc.unit)
		if err != nil {
			t.Fatalf("convert(%v,%q): %v", tc.value, tc.unit, err)
		}
		if math.Abs(got-tc.want) > 1e-12 {
			t.Fatalf("convert(%v,%q)=%v, want %v", tc.value, tc.unit, got, tc.want)
		}
	}
}

func BenchmarkEvaluatorAddPair(b *testing.B) {
	evaluator := NewEvaluator(DefaultConfig())
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if err := evaluator.AddPair(Pair{
			ID: strconv.Itoa(i),
			A:  float64(i),
			B:  float64(i) + 0.5,
		}); err != nil {
			b.Fatal(err)
		}
	}
}
