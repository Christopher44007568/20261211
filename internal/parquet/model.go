package parquet

import (
	"encoding/json"
	"fmt"
)

// PhysicalType is the Parquet Type enum used by ColumnMetaData and schema.
type PhysicalType int32

const (
	PhysicalBoolean           PhysicalType = 0
	PhysicalInt32             PhysicalType = 1
	PhysicalInt64             PhysicalType = 2
	PhysicalInt96             PhysicalType = 3
	PhysicalFloat             PhysicalType = 4
	PhysicalDouble            PhysicalType = 5
	PhysicalByteArray         PhysicalType = 6
	PhysicalFixedLenByteArray PhysicalType = 7
)

// PageType is the Parquet PageHeader.type enum.
type PageType int32

const (
	PageTypeData       PageType = 0
	PageTypeIndex      PageType = 1
	PageTypeDictionary PageType = 2
	PageTypeDataV2     PageType = 3
)

// String returns the stable Parquet page type name.
func (t PageType) String() string {
	switch t {
	case PageTypeData:
		return "DATA_PAGE"
	case PageTypeIndex:
		return "INDEX_PAGE"
	case PageTypeDictionary:
		return "DICTIONARY_PAGE"
	case PageTypeDataV2:
		return "DATA_PAGE_V2"
	default:
		return fmt.Sprintf("UNKNOWN_PAGE_TYPE_%d", int32(t))
	}
}

// MarshalJSON emits the stable enum name in JSON reports. The numeric code is
// still available in the adjacent *_code field.
func (t PageType) MarshalJSON() ([]byte, error) { return json.Marshal(t.String()) }

// Known reports whether the code is defined by the Parquet specification used
// by this scanner. Unknown codes are retained rather than skipped.
func (t PageType) Known() bool { return t >= PageTypeData && t <= PageTypeDataV2 }

// Encoding is the Parquet Encoding enum.
type Encoding int32

const (
	EncodingPlain                Encoding = 0
	EncodingPlainDictionary      Encoding = 2
	EncodingRLE                  Encoding = 3
	EncodingBitPacked            Encoding = 4
	EncodingDeltaBinaryPacked    Encoding = 5
	EncodingDeltaLengthByteArray Encoding = 6
	EncodingDeltaByteArray       Encoding = 7
	EncodingRLEDictionary        Encoding = 8
	EncodingByteStreamSplit      Encoding = 9
	EncodingALP                  Encoding = 10
)

// String returns the stable encoding name.
func (e Encoding) String() string {
	switch e {
	case EncodingPlain:
		return "PLAIN"
	case EncodingPlainDictionary:
		return "PLAIN_DICTIONARY"
	case EncodingRLE:
		return "RLE"
	case EncodingBitPacked:
		return "BIT_PACKED"
	case EncodingDeltaBinaryPacked:
		return "DELTA_BINARY_PACKED"
	case EncodingDeltaLengthByteArray:
		return "DELTA_LENGTH_BYTE_ARRAY"
	case EncodingDeltaByteArray:
		return "DELTA_BYTE_ARRAY"
	case EncodingRLEDictionary:
		return "RLE_DICTIONARY"
	case EncodingByteStreamSplit:
		return "BYTE_STREAM_SPLIT"
	case EncodingALP:
		return "ALP"
	default:
		return fmt.Sprintf("UNKNOWN_ENCODING_%d", int32(e))
	}
}

// MarshalJSON emits the stable encoding name.
func (e Encoding) MarshalJSON() ([]byte, error) { return json.Marshal(e.String()) }

// Known reports whether the encoding code is recognized.
func (e Encoding) Known() bool {
	switch e {
	case EncodingPlain, EncodingPlainDictionary, EncodingRLE, EncodingBitPacked,
		EncodingDeltaBinaryPacked, EncodingDeltaLengthByteArray,
		EncodingDeltaByteArray, EncodingRLEDictionary, EncodingByteStreamSplit,
		EncodingALP:
		return true
	default:
		return false
	}
}

// Codec is the Parquet CompressionCodec enum.
type Codec int32

const (
	CodecUncompressed  Codec = 0
	CodecSnappy        Codec = 1
	CodecGzip          Codec = 2
	CodecLZO           Codec = 3
	CodecBrotli        Codec = 4
	CodecLZ4Deprecated Codec = 5
	CodecZstd          Codec = 6
	CodecLZ4Raw        Codec = 7
)

// String returns the stable codec name.
func (c Codec) String() string {
	switch c {
	case CodecUncompressed:
		return "UNCOMPRESSED"
	case CodecSnappy:
		return "SNAPPY"
	case CodecGzip:
		return "GZIP"
	case CodecLZO:
		return "LZO"
	case CodecBrotli:
		return "BROTLI"
	case CodecLZ4Deprecated:
		return "LZ4"
	case CodecZstd:
		return "ZSTD"
	case CodecLZ4Raw:
		return "LZ4_RAW"
	default:
		return fmt.Sprintf("UNKNOWN_CODEC_%d", int32(c))
	}
}

// MarshalJSON emits the stable codec name.
func (c Codec) MarshalJSON() ([]byte, error) { return json.Marshal(c.String()) }

// Known reports whether the codec code is recognized.
func (c Codec) Known() bool { return c >= CodecUncompressed && c <= CodecLZ4Raw }

// Statistics contains the page-level Statistics fields needed by the scanner.
// Binary bounds are retained as raw PLAIN-encoded bytes.
type Statistics struct {
	Present bool   `json:"present"`
	Valid   bool   `json:"valid"`
	Error   string `json:"error,omitempty"`

	Max      []byte `json:"max,omitempty"`
	Min      []byte `json:"min,omitempty"`
	MaxValue []byte `json:"max_value,omitempty"`
	MinValue []byte `json:"min_value,omitempty"`

	HasNullCount     bool  `json:"has_null_count,omitempty"`
	NullCount        int64 `json:"null_count,omitempty"`
	HasDistinctCount bool  `json:"has_distinct_count,omitempty"`
	DistinctCount    int64 `json:"distinct_count,omitempty"`

	HasMaxExact bool `json:"has_is_max_value_exact,omitempty"`
	IsMaxExact  bool `json:"is_max_value_exact,omitempty"`
	HasMinExact bool `json:"has_is_min_value_exact,omitempty"`
	IsMinExact  bool `json:"is_min_value_exact,omitempty"`

	HasNaNCount bool  `json:"has_nan_count,omitempty"`
	NaNCount    int64 `json:"nan_count,omitempty"`
}

// Page is one decoded PageHeader plus the offsets derived from its framing.
type Page struct {
	Index int `json:"index"`

	// StreamOffset is the absolute file/stream offset of the first header byte.
	StreamOffset int64 `json:"offset"`
	// HeaderLength is the serialized Compact PageHeader length.
	HeaderLength int `json:"header_length"`
	// BodyOffset is the first byte after the header.
	BodyOffset int64 `json:"body_offset"`
	// BodySize is PageHeader.compressed_page_size and excludes the header.
	BodySize int32 `json:"body_size"`
	// EndOffset is the first offset after the page body.
	EndOffset int64 `json:"end_offset"`
	// TotalPageSize is HeaderLength + BodySize.
	TotalPageSize int64 `json:"total_page_size"`

	Type      PageType `json:"type"`
	TypeCode  int32    `json:"type_code"`
	TypeKnown bool     `json:"type_known"`

	UncompressedSize int32 `json:"uncompressed_size"`
	CompressedSize   int32 `json:"compressed_size"`

	HasCRC bool  `json:"has_crc,omitempty"`
	CRC    int32 `json:"crc,omitempty"`

	// DataVersion is 1 for DATA_PAGE and 2 for DATA_PAGE_V2.
	DataVersion int `json:"data_version,omitempty"`

	Encoding      Encoding `json:"encoding"`
	EncodingCode  int32    `json:"encoding_code"`
	EncodingKnown bool     `json:"encoding_known"`

	DefinitionEncoding     Encoding `json:"definition_level_encoding,omitempty"`
	DefinitionEncodingCode int32    `json:"definition_level_encoding_code,omitempty"`
	RepetitionEncoding     Encoding `json:"repetition_level_encoding,omitempty"`
	RepetitionEncodingCode int32    `json:"repetition_level_encoding_code,omitempty"`

	HasNumValues bool  `json:"has_num_values,omitempty"`
	NumValues    int32 `json:"num_values,omitempty"`

	HasNumNulls bool  `json:"has_num_nulls,omitempty"`
	NumNulls    int32 `json:"num_nulls,omitempty"`
	HasNumRows  bool  `json:"has_num_rows,omitempty"`
	NumRows     int32 `json:"num_rows,omitempty"`

	HasDefinitionLevelsByteLength bool  `json:"has_definition_levels_byte_length,omitempty"`
	DefinitionLevelsByteLength    int32 `json:"definition_levels_byte_length,omitempty"`
	HasRepetitionLevelsByteLength bool  `json:"has_repetition_levels_byte_length,omitempty"`
	RepetitionLevelsByteLength    int32 `json:"repetition_levels_byte_length,omitempty"`

	HasIsCompressed bool `json:"has_is_compressed,omitempty"`
	IsCompressed    bool `json:"is_compressed,omitempty"`

	StatsPresent bool        `json:"stats_present"`
	StatsValid   bool        `json:"stats_valid"`
	Stats        *Statistics `json:"statistics,omitempty"`
	StatsError   string      `json:"stats_error,omitempty"`

	Codec      Codec `json:"compression"`
	CodecCode  int32 `json:"compression_code"`
	CodecKnown bool  `json:"compression_known"`

	RowGroupIndex int `json:"row_group_index,omitempty"`
	ColumnIndex   int `json:"column_index,omitempty"`

	HeaderDecoded bool     `json:"header_decoded"`
	Valid         bool     `json:"valid"`
	Warnings      []string `json:"warnings,omitempty"`
	Errors        []string `json:"errors,omitempty"`
}

// FooterColumn is the subset of ColumnChunk/ColumnMetaData needed to locate
// and validate a column's pages.
type FooterColumn struct {
	RowGroupIndex int      `json:"row_group_index"`
	ColumnIndex   int      `json:"column_index"`
	Path          []string `json:"path"`

	PhysicalType      int32   `json:"physical_type"`
	Encodings         []int32 `json:"encodings,omitempty"`
	Codec             Codec   `json:"compression"`
	CodecCode         int32   `json:"compression_code"`
	NumValues         int64   `json:"num_values"`
	TotalUncompressed int64   `json:"total_uncompressed_size"`
	TotalCompressed   int64   `json:"total_compressed_size"`

	DataPageOffset       int64  `json:"data_page_offset"`
	IndexPageOffset      *int64 `json:"index_page_offset,omitempty"`
	DictionaryPageOffset *int64 `json:"dictionary_page_offset,omitempty"`

	OffsetIndexOffset *int64 `json:"offset_index_offset,omitempty"`
	OffsetIndexLength *int32 `json:"offset_index_length,omitempty"`
	ColumnIndexOffset *int64 `json:"column_index_offset,omitempty"`
	ColumnIndexLength *int32 `json:"column_index_length,omitempty"`

	Statistics *Statistics `json:"statistics,omitempty"`
}

// Footer is the decoded tail FileMetaData subset used by the file scanner.
type Footer struct {
	Version int32          `json:"version"`
	NumRows int64          `json:"num_rows"`
	Columns []FooterColumn `json:"columns"`
}

// PageLocation is one OffsetIndex.page_locations entry.
type PageLocation struct {
	Offset        int64 `json:"offset"`
	TotalPageSize int32 `json:"compressed_page_size"`
	FirstRowIndex int64 `json:"first_row_index"`
}

// ScanMetrics reports bounded scanner work.
type ScanMetrics struct {
	BytesConsumed  int64 `json:"bytes_consumed"`
	Pages          int   `json:"pages"`
	BufferBytes    int   `json:"buffer_bytes"`
	FooterBytes    int64 `json:"footer_bytes,omitempty"`
	ScannedRegions int   `json:"scanned_regions,omitempty"`
}

// ColumnReport compares one footer column chunk with its sequential scan.
type ColumnReport struct {
	RowGroupIndex int            `json:"row_group_index"`
	ColumnIndex   int            `json:"column_index"`
	Path          []string       `json:"path"`
	StartOffset   int64          `json:"start_offset"`
	RegionLength  int64          `json:"region_length"`
	Pages         int            `json:"pages"`
	ScannedBytes  int64          `json:"scanned_bytes"`
	OK            bool           `json:"ok"`
	Errors        []string       `json:"errors,omitempty"`
	Warnings      []string       `json:"warnings,omitempty"`
	PageLocations []PageLocation `json:"offset_index_locations,omitempty"`
}

// Report is the complete file scan result.
type Report struct {
	FilePath     string         `json:"file_path,omitempty"`
	FileSize     int64          `json:"file_size"`
	MagicOK      bool           `json:"magic_ok"`
	FooterOffset int64          `json:"footer_offset"`
	FooterLength int64          `json:"footer_length"`
	Footer       *Footer        `json:"footer,omitempty"`
	Pages        []Page         `json:"pages"`
	Columns      []ColumnReport `json:"columns"`
	Metrics      ScanMetrics    `json:"metrics"`
	OK           bool           `json:"ok"`
	Errors       []string       `json:"errors,omitempty"`
	Warnings     []string       `json:"warnings,omitempty"`
}
