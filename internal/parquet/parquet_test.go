package parquet_test

import (
	"bytes"
	"io"
	"os"
	"path/filepath"
	"reflect"
	"testing"

	"pagescan/internal/parquet"
)

func int64Value(value int64) *int64 { return &value }

func richFixtureOptions() parquet.FixtureOptions {
	zero := int64(0)
	four := int64(4)
	one := int64(1)
	return parquet.FixtureOptions{
		FileVersion: 1,
		Columns: []parquet.FixtureColumn{
			{
				Path:               []string{"id"},
				PhysicalType:       int32(parquet.PhysicalInt64),
				Codec:              parquet.CodecUncompressed,
				IncludeOffsetIndex: true,
				Pages: []parquet.FixturePage{
					{
						Type:      parquet.PageTypeDictionary,
						Encoding:  parquet.EncodingPlain,
						NumValues: 4,
						BodySize:  64,
					},
					{
						Type:      parquet.PageTypeData,
						Encoding:  parquet.EncodingRLEDictionary,
						NumValues: 4,
						BodySize:  128,
						Statistics: &parquet.FixtureStatistics{
							NullCount:     &zero,
							DistinctCount: &four,
							MinValue:      []byte("a"),
							MaxValue:      []byte("d"),
						},
					},
					{
						Type:         parquet.PageTypeDataV2,
						Encoding:     parquet.EncodingDeltaBinaryPacked,
						NumValues:    8,
						NumNulls:     1,
						NumRows:      8,
						BodySize:     96,
						IsCompressed: boolPointer(true),
						Statistics: &parquet.FixtureStatistics{
							NullCount: &one,
							MinValue:  []byte("2026"),
							MaxValue:  []byte("2027"),
						},
					},
				},
			},
			{
				Path:               []string{"payload", "name"},
				PhysicalType:       int32(parquet.PhysicalByteArray),
				Codec:              parquet.CodecZstd,
				IncludeOffsetIndex: true,
				Pages: []parquet.FixturePage{
					{
						Type:      parquet.PageTypeData,
						Encoding:  parquet.Encoding(99),
						NumValues: 2,
						BodySize:  40,
					},
				},
			},
		},
	}
}

func boolPointer(value bool) *bool { return &value }

func writeTempFixture(t *testing.T, options parquet.FixtureOptions) (string, *parquet.BuildResult) {
	t.Helper()
	file, err := os.CreateTemp(t.TempDir(), "pagescan-*.parquet")
	if err != nil {
		t.Fatal(err)
	}
	path := file.Name()
	result, err := parquet.BuildParquet(file, options)
	if err != nil {
		file.Close()
		t.Fatal(err)
	}
	if err := file.Close(); err != nil {
		t.Fatal(err)
	}
	return path, result
}

func TestScanRichGeneratedFile(t *testing.T) {
	path, result := writeTempFixture(t, richFixtureOptions())

	report, err := parquet.ScanFile(path, parquet.FileOptions{BufferSize: 4096})
	if err != nil {
		t.Fatalf("ScanFile returned error: %v", err)
	}
	if !report.OK {
		t.Fatalf("report not OK:\n%v", report.Errors)
	}
	if !report.MagicOK {
		t.Fatal("PAR1 magic not recognized")
	}
	if len(report.Pages) != 4 {
		t.Fatalf("page count = %d, want 4", len(report.Pages))
	}
	if len(report.Columns) != 2 {
		t.Fatalf("column reports = %d, want 2", len(report.Columns))
	}
	for _, column := range report.Columns {
		if !column.OK {
			t.Fatalf("column %s validation failed: %v", column.Path, column.Errors)
		}
		if len(column.PageLocations) != column.Pages {
			t.Fatalf("OffsetIndex locations = %d, pages = %d", len(column.PageLocations), column.Pages)
		}
	}

	expected := []parquet.BuiltPage{}
	for _, column := range result.Columns {
		expected = append(expected, column.Pages...)
	}
	for i, want := range expected {
		got := report.Pages[i]
		if got.StreamOffset != want.Offset {
			t.Errorf("page %d offset = %d, want %d", i, got.StreamOffset, want.Offset)
		}
		if got.HeaderLength != want.HeaderLength {
			t.Errorf("page %d header length = %d, want %d", i, got.HeaderLength, want.HeaderLength)
		}
		if got.BodyOffset != want.BodyOffset {
			t.Errorf("page %d body offset = %d, want %d", i, got.BodyOffset, want.BodyOffset)
		}
		if got.BodySize != want.BodySize {
			t.Errorf("page %d body size = %d, want %d", i, got.BodySize, want.BodySize)
		}
		if got.EndOffset != want.EndOffset {
			t.Errorf("page %d end offset = %d, want %d", i, got.EndOffset, want.EndOffset)
		}
		if !got.Valid {
			t.Errorf("page %d invalid: %v", i, got.Errors)
		}
	}

	dictionary := report.Pages[0]
	if dictionary.Type != parquet.PageTypeDictionary || dictionary.TypeCode != 2 {
		t.Fatalf("dictionary type = %s/%d", dictionary.Type, dictionary.TypeCode)
	}
	if dictionary.Encoding != parquet.EncodingPlain || dictionary.EncodingCode != 0 {
		t.Fatalf("dictionary encoding = %s/%d", dictionary.Encoding, dictionary.EncodingCode)
	}
	if dictionary.Codec != parquet.CodecUncompressed || dictionary.CodecCode != 0 {
		t.Fatalf("dictionary codec = %s/%d", dictionary.Codec, dictionary.CodecCode)
	}
	if dictionary.NumValues != 4 {
		t.Fatalf("dictionary num values = %d", dictionary.NumValues)
	}

	dataV1 := report.Pages[1]
	if dataV1.Type != parquet.PageTypeData || dataV1.DataVersion != 1 {
		t.Fatalf("V1 data type/version = %s/%d", dataV1.Type, dataV1.DataVersion)
	}
	if dataV1.Encoding != parquet.EncodingRLEDictionary || dataV1.EncodingCode != 8 {
		t.Fatalf("V1 encoding = %s/%d", dataV1.Encoding, dataV1.EncodingCode)
	}
	if !dataV1.StatsPresent || !dataV1.StatsValid || dataV1.Stats == nil {
		t.Fatalf("V1 stats not valid: present=%v valid=%v error=%s",
			dataV1.StatsPresent, dataV1.StatsValid, dataV1.StatsError)
	}
	if dataV1.Stats.NullCount != 0 || dataV1.Stats.DistinctCount != 4 {
		t.Fatalf("V1 stats counts = null %d distinct %d", dataV1.Stats.NullCount, dataV1.Stats.DistinctCount)
	}
	if string(dataV1.Stats.MinValue) != "a" || string(dataV1.Stats.MaxValue) != "d" {
		t.Fatalf("V1 stats bounds = %q/%q", dataV1.Stats.MinValue, dataV1.Stats.MaxValue)
	}

	dataV2 := report.Pages[2]
	if dataV2.Type != parquet.PageTypeDataV2 || dataV2.DataVersion != 2 {
		t.Fatalf("V2 type/version = %s/%d", dataV2.Type, dataV2.DataVersion)
	}
	if dataV2.Encoding != parquet.EncodingDeltaBinaryPacked || dataV2.EncodingCode != 5 {
		t.Fatalf("V2 encoding = %s/%d", dataV2.Encoding, dataV2.EncodingCode)
	}
	if dataV2.NumNulls != 1 || dataV2.NumRows != 8 || !dataV2.HasIsCompressed || !dataV2.IsCompressed {
		t.Fatalf("V2 fields wrong: nulls=%d rows=%d compressed=%v/%v",
			dataV2.NumNulls, dataV2.NumRows, dataV2.HasIsCompressed, dataV2.IsCompressed)
	}
	if dataV2.Codec != parquet.CodecUncompressed {
		t.Fatalf("V2 codec = %s", dataV2.Codec)
	}

	unknown := report.Pages[3]
	if unknown.Codec != parquet.CodecZstd || unknown.CodecCode != 6 {
		t.Fatalf("unknown-encoding page codec = %s/%d", unknown.Codec, unknown.CodecCode)
	}
	if unknown.EncodingCode != 99 || unknown.EncodingKnown {
		t.Fatalf("unknown encoding was not retained: code=%d known=%v", unknown.EncodingCode, unknown.EncodingKnown)
	}
	if unknown.StreamOffset != result.Columns[1].Pages[0].Offset {
		t.Fatalf("unknown encoding page offset changed")
	}
	if len(unknown.Warnings) == 0 {
		t.Fatal("unknown encoding should produce a warning while remaining scanned")
	}
}

func TestChunkBoundariesDoNotChangePages(t *testing.T) {
	path, result := writeTempFixture(t, richFixtureOptions())
	file, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer file.Close()

	chunkSizes := []int{1, 2, 3, 7, 16, 64, 4096}
	for columnIndex, column := range result.Columns {
		options := parquet.ScanOptions{
			StartOffset: column.StartOffset,
			Codec:       column.Spec.Codec,
			CodecKnown:  column.Spec.Codec.Known(),
			BufferSize:  4096,
		}
		expected, _, err := parquet.ScanReader(
			io.NewSectionReader(file, column.StartOffset, column.TotalCompressed), options)
		if err != nil {
			t.Fatalf("column %d baseline scan: %v", columnIndex, err)
		}

		for _, chunkSize := range chunkSizes {
			chunked := parquet.NewChunkReader(
				io.NewSectionReader(file, column.StartOffset, column.TotalCompressed), chunkSize)
			got, metrics, err := parquet.ScanReader(chunked, options)
			if err != nil {
				t.Fatalf("column %d chunk %d scan: %v", columnIndex, chunkSize, err)
			}
			if metrics.BufferBytes != 4096 {
				t.Fatalf("buffer bytes = %d", metrics.BufferBytes)
			}
			if !reflect.DeepEqual(got, expected) {
				t.Fatalf("column %d chunk %d pages differ from contiguous scan", columnIndex, chunkSize)
			}
		}
	}
}

func TestCorruptStatisticsValueStillLocatesBody(t *testing.T) {
	nullCount := int64(12345)
	options := parquet.FixtureOptions{
		Columns: []parquet.FixtureColumn{{
			Path:  []string{"score"},
			Codec: parquet.CodecUncompressed,
			Pages: []parquet.FixturePage{{
				Type:      parquet.PageTypeData,
				Encoding:  parquet.EncodingPlain,
				NumValues: 3,
				BodySize:  32,
				Statistics: &parquet.FixtureStatistics{
					NullCount: &nullCount,
					MinValue:  []byte("abcdefgh"),
					MaxValue:  []byte("stuvwxyz"),
				},
			}},
		}},
	}

	var raw bytes.Buffer
	result, err := parquet.BuildParquet(&raw, options)
	if err != nil {
		t.Fatal(err)
	}
	page := result.Columns[0].Pages[0]
	header := page.Header
	nullValueOffset := bytes.Index(header, []byte{0xf2, 0xc0, 0x01})
	if nullValueOffset < 0 {
		t.Fatal("could not locate encoded null_count varint in header")
	}
	mutated := append([]byte(nil), raw.Bytes()...)
	mutated[page.Offset+int64(nullValueOffset)] = 0xff

	path := filepath.Join(t.TempDir(), "corrupt-stats.parquet")
	if err := os.WriteFile(path, mutated, 0o600); err != nil {
		t.Fatal(err)
	}

	report, err := parquet.ScanFile(path, parquet.FileOptions{})
	if err != nil {
		t.Fatalf("ScanFile with corrupt stats returned error: %v", err)
	}
	if !report.OK {
		t.Fatalf("structural scan should remain OK despite corrupted stats: %v", report.Errors)
	}
	if len(report.Pages) != 1 {
		t.Fatalf("page count = %d, want 1", len(report.Pages))
	}
	got := report.Pages[0]
	if got.StreamOffset != page.Offset || got.BodyOffset != page.BodyOffset || got.EndOffset != page.EndOffset {
		t.Fatalf("offsets changed after stats corruption: %+v want %+v", got, page)
	}
	if got.BodySize != 32 || got.HeaderLength != page.HeaderLength {
		t.Fatalf("framing sizes changed: header=%d body=%d", got.HeaderLength, got.BodySize)
	}
	if !got.StatsPresent || got.Stats == nil {
		t.Fatal("statistics should still be present")
	}
}

func TestTruncatedHeaderAtEOFIsErrorWithoutLosingPriorPage(t *testing.T) {
	path, result := writeTempFixture(t, richFixtureOptions())
	original, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	firstColumn := result.Columns[0]
	firstPage := firstColumn.Pages[0]

	// Keep the complete first dictionary page and only the first few bytes of
	// the following header. A contiguous reader must report the first page and
	// a truncation error for the incomplete second header.
	cut := firstPage.EndOffset + int64(firstColumn.Pages[1].HeaderLength/2)
	truncated := original[:cut]
	truncPath := filepath.Join(t.TempDir(), "truncated.parquet")
	if err := os.WriteFile(truncPath, truncated, 0o600); err != nil {
		t.Fatal(err)
	}

	file, err := os.Open(truncPath)
	if err != nil {
		t.Fatal(err)
	}
	defer file.Close()
	pages, _, err := parquet.ScanReader(
		io.NewSectionReader(file, firstColumn.StartOffset, cut-firstColumn.StartOffset),
		parquet.ScanOptions{StartOffset: firstColumn.StartOffset, Codec: parquet.CodecUncompressed})
	if err == nil {
		t.Fatal("expected truncated header error")
	}
	if len(pages) != 1 {
		t.Fatalf("scanned pages before truncation = %d, want 1", len(pages))
	}
	if pages[0].StreamOffset != firstPage.Offset || pages[0].EndOffset != firstPage.EndOffset {
		t.Fatalf("prior page offsets changed: %+v", pages[0])
	}
}
