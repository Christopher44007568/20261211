package parquet

import (
	"fmt"

	"pagescan/internal/compact"
)

const maxStatisticsBinary = 64 * 1024 * 1024

// DecodeStatistics decodes a Parquet Statistics struct. Corrupt or unknown
// optional fields are recorded on the returned value instead of preventing
// the surrounding page framing from being parsed.
func DecodeStatistics(c *compact.Cursor) (*Statistics, error) {
	stats := &Statistics{Present: true, Valid: true}
	lastID := int32(0)
	for {
		header, err := compact.ReadFieldHeader(c, &lastID)
		if err != nil {
			stats.Valid = false
			stats.Error = err.Error()
			return stats, err
		}
		if header.Stop {
			return stats, nil
		}

		switch header.ID {
		case 1:
			stats.Max, err = compact.ReadBinary(c, maxStatisticsBinary)
		case 2:
			stats.Min, err = compact.ReadBinary(c, maxStatisticsBinary)
		case 3:
			stats.HasNullCount = true
			stats.NullCount, err = compact.ReadI64(c)
		case 4:
			stats.HasDistinctCount = true
			stats.DistinctCount, err = compact.ReadI64(c)
		case 5:
			stats.MaxValue, err = compact.ReadBinary(c, maxStatisticsBinary)
		case 6:
			stats.MinValue, err = compact.ReadBinary(c, maxStatisticsBinary)
		case 7:
			stats.HasMaxExact = true
			stats.IsMaxExact = header.Type == compact.TypeBoolTrue
		case 8:
			stats.HasMinExact = true
			stats.IsMinExact = header.Type == compact.TypeBoolTrue
		case 9:
			stats.HasNaNCount = true
			stats.NaNCount, err = compact.ReadI64(c)
		case 10:
			err = compact.SkipStruct(c)
		default:
			err = compact.SkipFieldValue(c, header.Type)
		}
		if err != nil {
			stats.Valid = false
			stats.Error = fmt.Sprintf("statistics field %d: %v", header.ID, err)
			return stats, err
		}
	}
}

func decodeDataPageHeader(c *compact.Cursor, page *Page) error {
	page.DataVersion = 1
	lastID := int32(0)
	for {
		header, err := compact.ReadFieldHeader(c, &lastID)
		if err != nil {
			return err
		}
		if header.Stop {
			return nil
		}

		switch header.ID {
		case 1:
			page.HasNumValues = true
			page.NumValues, err = compact.ReadI32(c)
		case 2:
			page.EncodingCode, err = compact.ReadI32(c)
			page.Encoding = Encoding(page.EncodingCode)
			page.EncodingKnown = page.Encoding.Known()
		case 3:
			page.DefinitionEncodingCode, err = compact.ReadI32(c)
			page.DefinitionEncoding = Encoding(page.DefinitionEncodingCode)
		case 4:
			page.RepetitionEncodingCode, err = compact.ReadI32(c)
			page.RepetitionEncoding = Encoding(page.RepetitionEncodingCode)
		case 5:
			page.Stats, err = DecodeStatistics(c)
			page.StatsPresent = true
			if page.Stats != nil {
				page.StatsValid = page.Stats.Valid
				page.StatsError = page.Stats.Error
			}
		default:
			err = compact.SkipFieldValue(c, header.Type)
		}
		if err != nil {
			return fmt.Errorf("DataPageHeader field %d: %w", header.ID, err)
		}
	}
}

func decodeDictionaryPageHeader(c *compact.Cursor, page *Page) error {
	lastID := int32(0)
	for {
		header, err := compact.ReadFieldHeader(c, &lastID)
		if err != nil {
			return err
		}
		if header.Stop {
			return nil
		}
		switch header.ID {
		case 1:
			page.HasNumValues = true
			page.NumValues, err = compact.ReadI32(c)
		case 2:
			page.EncodingCode, err = compact.ReadI32(c)
			page.Encoding = Encoding(page.EncodingCode)
			page.EncodingKnown = page.Encoding.Known()
		case 3:
			page.HasIsCompressed = true
			page.IsCompressed = header.Type == compact.TypeBoolTrue
		default:
			err = compact.SkipFieldValue(c, header.Type)
		}
		if err != nil {
			return fmt.Errorf("DictionaryPageHeader field %d: %w", header.ID, err)
		}
	}
}

func decodeDataPageV2Header(c *compact.Cursor, page *Page) error {
	page.DataVersion = 2
	lastID := int32(0)
	for {
		header, err := compact.ReadFieldHeader(c, &lastID)
		if err != nil {
			return err
		}
		if header.Stop {
			return nil
		}
		switch header.ID {
		case 1:
			page.HasNumValues = true
			page.NumValues, err = compact.ReadI32(c)
		case 2:
			page.HasNumNulls = true
			page.NumNulls, err = compact.ReadI32(c)
		case 3:
			page.HasNumRows = true
			page.NumRows, err = compact.ReadI32(c)
		case 4:
			page.EncodingCode, err = compact.ReadI32(c)
			page.Encoding = Encoding(page.EncodingCode)
			page.EncodingKnown = page.Encoding.Known()
		case 5:
			page.HasDefinitionLevelsByteLength = true
			page.DefinitionLevelsByteLength, err = compact.ReadI32(c)
		case 6:
			page.HasRepetitionLevelsByteLength = true
			page.RepetitionLevelsByteLength, err = compact.ReadI32(c)
		case 7:
			page.HasIsCompressed = true
			page.IsCompressed = header.Type == compact.TypeBoolTrue
		case 8:
			page.Stats, err = DecodeStatistics(c)
			page.StatsPresent = true
			if page.Stats != nil {
				page.StatsValid = page.Stats.Valid
				page.StatsError = page.Stats.Error
			}
		default:
			err = compact.SkipFieldValue(c, header.Type)
		}
		if err != nil {
			return fmt.Errorf("DataPageHeaderV2 field %d: %w", header.ID, err)
		}
	}
}

// DecodePageHeader reads one PageHeader from c. The cursor position after
// success is immediately after the serialized header. The returned Page's
// HeaderLength is the number of bytes consumed by this call.
func DecodePageHeader(c *compact.Cursor, index int, streamOffset int64, codec Codec, codecKnown bool) (*Page, error) {
	page := &Page{
		Index:        index,
		StreamOffset: streamOffset,
		Codec:        codec,
		CodecCode:    int32(codec),
		CodecKnown:   codecKnown,
		Warnings:     []string{},
		Errors:       []string{},
	}
	before := c.Consumed()
	lastID := int32(0)

	for {
		header, err := compact.ReadFieldHeader(c, &lastID)
		if err != nil {
			page.Errors = append(page.Errors, err.Error())
			return page, fmt.Errorf("page %d header at offset %d: %w", index, streamOffset, err)
		}
		if header.Stop {
			break
		}

		switch header.ID {
		case 1:
			page.TypeCode, err = compact.ReadI32(c)
			page.Type = PageType(page.TypeCode)
			page.TypeKnown = page.Type.Known()
			if !page.TypeKnown {
				page.Warnings = append(page.Warnings, fmt.Sprintf("unknown page type code %d", page.TypeCode))
			}
		case 2:
			page.UncompressedSize, err = compact.ReadI32(c)
		case 3:
			page.CompressedSize, err = compact.ReadI32(c)
		case 4:
			page.HasCRC = true
			page.CRC, err = compact.ReadI32(c)
		case 5:
			err = decodeDataPageHeader(c, page)
		case 6:
			err = compact.SkipStruct(c)
		case 7:
			err = decodeDictionaryPageHeader(c, page)
		case 8:
			err = decodeDataPageV2Header(c, page)
		default:
			err = compact.SkipFieldValue(c, header.Type)
		}
		if err != nil {
			page.Errors = append(page.Errors, err.Error())
			return page, fmt.Errorf("page %d PageHeader field %d: %w", index, header.ID, err)
		}
	}

	page.HeaderLength = int(c.Consumed() - before)
	page.BodyOffset = page.StreamOffset + int64(page.HeaderLength)
	page.BodySize = page.CompressedSize
	page.EndOffset = page.BodyOffset + int64(page.BodySize)
	page.TotalPageSize = int64(page.HeaderLength) + int64(page.BodySize)
	page.HeaderDecoded = true

	if page.UncompressedSize < 0 {
		page.Errors = append(page.Errors, "negative uncompressed_page_size")
	}
	if page.CompressedSize < 0 {
		page.Errors = append(page.Errors, "negative compressed_page_size")
	}
	if page.HeaderLength <= 0 {
		page.Errors = append(page.Errors, "empty page header")
	}
	if !page.EncodingKnown && page.HasNumValues {
		page.Warnings = append(page.Warnings, fmt.Sprintf("unknown encoding code %d", page.EncodingCode))
	}
	if page.StatsPresent && !page.StatsValid {
		page.Warnings = append(page.Warnings, "corrupt or incomplete statistics")
	}
	page.Valid = len(page.Errors) == 0
	return page, nil
}
