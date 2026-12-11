package parquet

import (
	"encoding/binary"
	"io"

	"pagescan/internal/compact"
)

// FixtureStatistics is a test-friendly Statistics value.
type FixtureStatistics struct {
	NullCount     *int64
	DistinctCount *int64
	Max           []byte
	Min           []byte
	MaxValue      []byte
	MinValue      []byte
	NaNCount      *int64
}

// FixturePage describes one page in a generated Parquet-layout fixture.
type FixturePage struct {
	Type             PageType
	Encoding         Encoding
	NumValues        int32
	UncompressedSize int32
	BodySize         int32
	BodyPattern      byte
	Statistics       *FixtureStatistics

	NumNulls                   int32
	NumRows                    int32
	DefinitionLevelsByteLength int32
	RepetitionLevelsByteLength int32
	IsCompressed               *bool
}

// FixtureColumn describes one footer column chunk and its pages.
type FixtureColumn struct {
	Path               []string
	PhysicalType       int32
	Codec              Codec
	Encodings          []int32
	Pages              []FixturePage
	IncludeOffsetIndex bool
}

// FixtureOptions controls generated fixture layout.
type FixtureOptions struct {
	FileVersion int32
	Columns     []FixtureColumn
}

// BuiltPage records exact generated page locations.
type BuiltPage struct {
	Spec         FixturePage
	Offset       int64
	HeaderLength int
	BodyOffset   int64
	BodySize     int32
	EndOffset    int64
	Header       []byte
	Location     PageLocation
}

// BuiltColumn records generated column and optional OffsetIndex locations.
type BuiltColumn struct {
	Spec              FixtureColumn
	StartOffset       int64
	EndOffset         int64
	TotalCompressed   int64
	Pages             []BuiltPage
	OffsetIndexOffset int64
	OffsetIndexLength int32
	Locations         []PageLocation
}

// BuildResult contains the expected offsets for assertions.
type BuildResult struct {
	FileSize     int64
	FooterOffset int64
	FooterLength int64
	FooterBytes  []byte
	Columns      []BuiltColumn
}

type countingWriter struct {
	writer io.Writer
	count  int64
}

func (w *countingWriter) Write(p []byte) (int, error) {
	n, err := w.writer.Write(p)
	w.count += int64(n)
	return n, err
}

func encodeFixtureStatistics(stats *FixtureStatistics) []byte {
	if stats == nil {
		return nil
	}
	encoder := compact.NewStructEncoder()
	if len(stats.Max) > 0 {
		encoder.WriteBinaryField(1, stats.Max)
	}
	if len(stats.Min) > 0 {
		encoder.WriteBinaryField(2, stats.Min)
	}
	if stats.NullCount != nil {
		encoder.WriteI64Field(3, *stats.NullCount)
	}
	if stats.DistinctCount != nil {
		encoder.WriteI64Field(4, *stats.DistinctCount)
	}
	if len(stats.MaxValue) > 0 {
		encoder.WriteBinaryField(5, stats.MaxValue)
	}
	if len(stats.MinValue) > 0 {
		encoder.WriteBinaryField(6, stats.MinValue)
	}
	if stats.NaNCount != nil {
		encoder.WriteI64Field(9, *stats.NaNCount)
	}
	return encoder.Finish()
}

func encodeFixturePageHeader(page FixturePage) []byte {
	encoder := compact.NewStructEncoder()
	pageType := page.Type
	if pageType == 0 && page.Encoding == 0 && page.NumValues == 0 && page.BodySize == 0 {
		// Keep zero-value test pages explicit at call sites; this branch only
		// protects accidental empty construction.
		pageType = PageTypeData
	}
	encoding := page.Encoding
	if encoding == 0 && pageType != PageTypeIndex {
		encoding = EncodingPlain
	}
	numValues := page.NumValues
	if numValues == 0 {
		numValues = 10
	}
	bodySize := page.BodySize
	if bodySize == 0 {
		bodySize = 16
	}
	uncompressedSize := page.UncompressedSize
	if uncompressedSize == 0 {
		uncompressedSize = bodySize
	}

	encoder.WriteI32Field(1, int32(pageType))
	encoder.WriteI32Field(2, uncompressedSize)
	encoder.WriteI32Field(3, bodySize)

	switch pageType {
	case PageTypeData:
		header := compact.NewStructEncoder()
		header.WriteI32Field(1, numValues)
		header.WriteI32Field(2, int32(encoding))
		header.WriteI32Field(3, int32(EncodingRLE))
		header.WriteI32Field(4, int32(EncodingRLE))
		if statsBytes := encodeFixtureStatistics(page.Statistics); statsBytes != nil {
			header.WriteStructField(5, statsBytes)
		}
		encoder.WriteStructField(5, header.Finish())
	case PageTypeDictionary:
		header := compact.NewStructEncoder()
		header.WriteI32Field(1, numValues)
		header.WriteI32Field(2, int32(encoding))
		encoder.WriteStructField(7, header.Finish())
	case PageTypeDataV2:
		header := compact.NewStructEncoder()
		header.WriteI32Field(1, numValues)
		header.WriteI32Field(2, page.NumNulls)
		rows := page.NumRows
		if rows == 0 {
			rows = numValues
		}
		header.WriteI32Field(3, rows)
		header.WriteI32Field(4, int32(encoding))
		header.WriteI32Field(5, page.DefinitionLevelsByteLength)
		header.WriteI32Field(6, page.RepetitionLevelsByteLength)
		compressed := true
		if page.IsCompressed != nil {
			compressed = *page.IsCompressed
		}
		header.WriteBoolField(7, compressed)
		if statsBytes := encodeFixtureStatistics(page.Statistics); statsBytes != nil {
			header.WriteStructField(8, statsBytes)
		}
		encoder.WriteStructField(8, header.Finish())
	case PageTypeIndex:
		encoder.WriteStructField(6, compact.NewStructEncoder().Finish())
	}

	return encoder.Finish()
}

func encodeOffsetIndex(locations []PageLocation) []byte {
	encoder := compact.NewStructEncoder()
	encodedLocations := make([][]byte, len(locations))
	for i, location := range locations {
		locationEncoder := compact.NewStructEncoder()
		locationEncoder.WriteI64Field(1, location.Offset)
		locationEncoder.WriteI32Field(2, location.TotalPageSize)
		locationEncoder.WriteI64Field(3, location.FirstRowIndex)
		encodedLocations[i] = locationEncoder.Finish()
	}
	encoder.WriteStructListField(1, encodedLocations)
	return encoder.Finish()
}

func writeDeterministicBody(writer *countingWriter, size int32, pattern byte, scratch []byte) error {
	for i := range scratch {
		scratch[i] = pattern
	}
	remaining := int64(size)
	for remaining > 0 {
		n := int64(len(scratch))
		if remaining < n {
			n = remaining
		}
		if _, err := writer.Write(scratch[:n]); err != nil {
			return err
		}
		remaining -= n
	}
	return nil
}

// BuildParquet writes a structurally ordered Parquet-layout fixture. Page
// bodies are deterministic filler and are not compressed or encoded values;
// the scanner under test is a header/offset scanner.
func BuildParquet(output io.Writer, options FixtureOptions) (*BuildResult, error) {
	writer := &countingWriter{writer: output}
	if _, err := writer.Write([]byte(Magic)); err != nil {
		return nil, err
	}

	result := &BuildResult{Columns: make([]BuiltColumn, 0, len(options.Columns))}
	bodyScratch := make([]byte, 32*1024)
	var totalRows int64
	var totalUncompressed int64

	for columnIndex, column := range options.Columns {
		built := BuiltColumn{Spec: column, Pages: []BuiltPage{}}
		built.StartOffset = writer.count

		for pageIndex, pageSpec := range column.Pages {
			header := encodeFixturePageHeader(pageSpec)
			pageOffset := writer.count
			if _, err := writer.Write(header); err != nil {
				return nil, err
			}
			bodyOffset := writer.count
			bodySize := pageSpec.BodySize
			if bodySize == 0 {
				bodySize = 16
			}
			pattern := pageSpec.BodyPattern
			if pattern == 0 {
				pattern = byte(0x40 + columnIndex*7 + pageIndex)
			}
			if err := writeDeterministicBody(writer, bodySize, pattern, bodyScratch); err != nil {
				return nil, err
			}
			endOffset := writer.count
			location := PageLocation{
				Offset:        pageOffset,
				TotalPageSize: int32(len(header) + int(bodySize)),
				FirstRowIndex: int64(pageIndex * 1000),
			}
			built.Pages = append(built.Pages, BuiltPage{
				Spec:         pageSpec,
				Offset:       pageOffset,
				HeaderLength: len(header),
				BodyOffset:   bodyOffset,
				BodySize:     bodySize,
				EndOffset:    endOffset,
				Header:       header,
				Location:     location,
			})
			built.Locations = append(built.Locations, location)
			totalRows += int64(pageSpec.NumValues)
			totalUncompressed += int64(pageSpec.UncompressedSize) + int64(bodySize)
		}

		built.EndOffset = writer.count
		built.TotalCompressed = built.EndOffset - built.StartOffset

		if column.IncludeOffsetIndex {
			indexBytes := encodeOffsetIndex(built.Locations)
			built.OffsetIndexOffset = writer.count
			if _, err := writer.Write(indexBytes); err != nil {
				return nil, err
			}
			built.OffsetIndexLength = int32(len(indexBytes))
		}

		result.Columns = append(result.Columns, built)
	}

	chunkList := make([][]byte, 0, len(result.Columns))
	schemaElements := [][]byte{}

	rootSchema := compact.NewStructEncoder()
	rootSchema.WriteBinaryField(4, []byte("schema"))
	schemaElements = append(schemaElements, rootSchema.Finish())

	for columnIndex, built := range result.Columns {
		column := built.Spec
		physicalType := column.PhysicalType
		if physicalType == 0 {
			physicalType = int32(PhysicalByteArray)
		}

		schema := compact.NewStructEncoder()
		schema.WriteI32Field(1, physicalType)
		schema.WriteI32Field(3, 1) // OPTIONAL
		name := "column"
		if len(column.Path) > 0 && column.Path[len(column.Path)-1] != "" {
			name = column.Path[len(column.Path)-1]
		} else {
			name = "column_" + itoa(columnIndex)
		}
		schema.WriteBinaryField(4, []byte(name))
		schemaElements = append(schemaElements, schema.Finish())

		metadata := compact.NewStructEncoder()
		metadata.WriteI32Field(1, physicalType)
		encodings := column.Encodings
		if len(encodings) == 0 {
			encodings = []int32{int32(EncodingPlain), int32(EncodingRLE)}
			for _, page := range built.Pages {
				encodings = append(encodings, int32(page.Spec.Encoding))
			}
		}
		metadata.WriteI32ListField(2, dedupeInt32(encodings))
		pathValues := make([][]byte, len(column.Path))
		for i, part := range column.Path {
			pathValues[i] = []byte(part)
		}
		if len(pathValues) == 0 {
			pathValues = [][]byte{[]byte(name)}
		}
		metadata.WriteBinaryListField(3, pathValues)
		codec := column.Codec
		if codec == 0 && len(column.Pages) > 0 {
			codec = CodecUncompressed
		}
		metadata.WriteI32Field(4, int32(codec))

		var numValues int64
		var dataOffset int64
		var dictionaryOffset int64
		var indexOffset int64
		for _, page := range built.Pages {
			numValues += int64(page.Spec.NumValues)
			switch page.Spec.Type {
			case PageTypeData, PageTypeDataV2:
				if dataOffset == 0 {
					dataOffset = page.Offset
				}
			case PageTypeDictionary:
				if dictionaryOffset == 0 {
					dictionaryOffset = page.Offset
				}
			case PageTypeIndex:
				if indexOffset == 0 {
					indexOffset = page.Offset
				}
			}
		}
		metadata.WriteI64Field(5, numValues)
		metadata.WriteI64Field(6, built.TotalCompressed)
		metadata.WriteI64Field(7, built.TotalCompressed)
		metadata.WriteI64Field(9, dataOffset)
		if indexOffset != 0 {
			metadata.WriteI64Field(10, indexOffset)
		}
		if dictionaryOffset != 0 {
			metadata.WriteI64Field(11, dictionaryOffset)
		}
		metadataBytes := metadata.Finish()

		chunk := compact.NewStructEncoder()
		chunk.WriteI64Field(2, 0) // deprecated file_offset
		chunk.WriteStructField(3, metadataBytes)
		if built.OffsetIndexOffset != 0 {
			chunk.WriteI64Field(4, built.OffsetIndexOffset)
			chunk.WriteI32Field(5, built.OffsetIndexLength)
		}
		chunkList = append(chunkList, chunk.Finish())
	}

	rowGroup := compact.NewStructEncoder()
	rowGroup.WriteStructListField(1, chunkList)
	rowGroup.WriteI64Field(2, totalUncompressed)
	rowGroup.WriteI64Field(3, totalRows)
	rowGroup.WriteI64Field(6, sumColumnCompressed(result.Columns))
	rowGroupBytes := rowGroup.Finish()

	footer := compact.NewStructEncoder()
	version := options.FileVersion
	if version == 0 {
		version = 1
	}
	footer.WriteI32Field(1, version)
	footer.WriteStructListField(2, schemaElements)
	footer.WriteI64Field(3, totalRows)
	footer.WriteStructListField(4, [][]byte{rowGroupBytes})
	footer.WriteBinaryField(6, []byte("pagescan-fixture/1.0"))
	footerBytes := footer.Finish()

	result.FooterOffset = writer.count
	if _, err := writer.Write(footerBytes); err != nil {
		return nil, err
	}
	result.FooterLength = int64(len(footerBytes))
	result.FooterBytes = footerBytes

	var tail [8]byte
	binary.LittleEndian.PutUint32(tail[:4], uint32(len(footerBytes)))
	copy(tail[4:], Magic)
	if _, err := writer.Write(tail[:]); err != nil {
		return nil, err
	}
	result.FileSize = writer.count
	return result, nil
}

func sumColumnCompressed(columns []BuiltColumn) int64 {
	var total int64
	for _, column := range columns {
		total += column.TotalCompressed
	}
	return total
}

func dedupeInt32(values []int32) []int32 {
	seen := make(map[int32]struct{}, len(values))
	result := make([]int32, 0, len(values))
	for _, value := range values {
		if _, ok := seen[value]; ok {
			continue
		}
		seen[value] = struct{}{}
		result = append(result, value)
	}
	return result
}

func itoa(value int) string {
	if value == 0 {
		return "0"
	}
	negative := value < 0
	if negative {
		value = -value
	}
	var digits [20]byte
	index := len(digits)
	for value > 0 {
		index--
		digits[index] = byte('0' + value%10)
		value /= 10
	}
	if negative {
		index--
		digits[index] = '-'
	}
	return string(digits[index:])
}
