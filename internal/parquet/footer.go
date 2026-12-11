package parquet

import (
	"fmt"

	"pagescan/internal/compact"
)

func decodeColumnMetaData(c *compact.Cursor, column *FooterColumn) error {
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
			column.PhysicalType, err = compact.ReadI32(c)
		case 2:
			column.Encodings, err = readI32List(c)
		case 3:
			column.Path, err = readStringList(c)
		case 4:
			codec, readErr := compact.ReadI32(c)
			err = readErr
			column.CodecCode = codec
			column.Codec = Codec(codec)
		case 5:
			column.NumValues, err = compact.ReadI64(c)
		case 6:
			column.TotalUncompressed, err = compact.ReadI64(c)
		case 7:
			column.TotalCompressed, err = compact.ReadI64(c)
		case 8:
			err = compact.SkipList(c) // list<KeyValue>
		case 9:
			column.DataPageOffset, err = compact.ReadI64(c)
		case 10:
			value, readErr := compact.ReadI64(c)
			err = readErr
			column.IndexPageOffset = &value
		case 11:
			value, readErr := compact.ReadI64(c)
			err = readErr
			column.DictionaryPageOffset = &value
		case 12:
			column.Statistics, err = DecodeStatistics(c)
			if column.Statistics != nil && !column.Statistics.Valid {
				// Footer statistics are contextual only. Keep the column's
				// offsets and codec authoritative for page location.
				err = nil
			}
		case 13:
			err = compact.SkipList(c) // list<PageEncodingStats>
		case 14:
			_, err = compact.ReadI64(c) // bloom_filter_offset
		case 15:
			_, err = compact.ReadI32(c) // bloom_filter_length
		case 16:
			err = compact.SkipStruct(c) // SizeStatistics
		case 17:
			err = compact.SkipStruct(c) // GeospatialStatistics
		default:
			err = compact.SkipFieldValue(c, header.Type)
		}
		if err != nil {
			return fmt.Errorf("ColumnMetaData field %d: %w", header.ID, err)
		}
	}
}

func decodeColumnChunk(c *compact.Cursor, rowGroupIndex int, columnIndex int) (FooterColumn, error) {
	column := FooterColumn{RowGroupIndex: rowGroupIndex, ColumnIndex: columnIndex}
	lastID := int32(0)
	for {
		header, err := compact.ReadFieldHeader(c, &lastID)
		if err != nil {
			return column, err
		}
		if header.Stop {
			return column, nil
		}
		switch header.ID {
		case 1:
			_, err = compact.ReadBinary(c, 1<<20) // file_path
		case 2:
			_, err = compact.ReadI64(c) // deprecated file_offset
		case 3:
			err = decodeColumnMetaData(c, &column)
		case 4:
			value, readErr := compact.ReadI64(c)
			err = readErr
			column.OffsetIndexOffset = &value
		case 5:
			value, readErr := compact.ReadI32(c)
			err = readErr
			column.OffsetIndexLength = &value
		case 6:
			value, readErr := compact.ReadI64(c)
			err = readErr
			column.ColumnIndexOffset = &value
		case 7:
			value, readErr := compact.ReadI32(c)
			err = readErr
			column.ColumnIndexLength = &value
		case 8:
			err = compact.SkipStruct(c) // ColumnCryptoMetaData union
		case 9:
			_, err = compact.ReadBinary(c, 1<<20) // encrypted_column_metadata
		default:
			err = compact.SkipFieldValue(c, header.Type)
		}
		if err != nil {
			return column, fmt.Errorf("ColumnChunk field %d: %w", header.ID, err)
		}
	}
}

func decodeRowGroup(c *compact.Cursor, rowGroupIndex int) ([]FooterColumn, error) {
	var columns []FooterColumn
	lastID := int32(0)
	for {
		header, err := compact.ReadFieldHeader(c, &lastID)
		if err != nil {
			return nil, err
		}
		if header.Stop {
			return columns, nil
		}
		switch header.ID {
		case 1:
			count, elementType, listErr := compact.ReadListHeader(c)
			if listErr != nil {
				return nil, listErr
			}
			if elementType != compact.TypeStruct {
				return nil, fmt.Errorf("RowGroup.columns has element type 0x%02x", elementType)
			}
			columns = make([]FooterColumn, 0, count)
			for i := 0; i < count; i++ {
				column, decodeErr := decodeColumnChunk(c, rowGroupIndex, i)
				if decodeErr != nil {
					return columns, fmt.Errorf("row group %d column %d: %w", rowGroupIndex, i, decodeErr)
				}
				columns = append(columns, column)
			}
		case 2:
			_, err = compact.ReadI64(c) // total_byte_size
		case 3:
			_, err = compact.ReadI64(c) // num_rows
		case 4:
			err = compact.SkipList(c) // sorting_columns
		case 5:
			_, err = compact.ReadI64(c) // deprecated file_offset
		case 6:
			_, err = compact.ReadI64(c) // total_compressed_size
		case 7:
			_, err = compact.ReadI32(c) // ordinal i16
		default:
			err = compact.SkipFieldValue(c, header.Type)
		}
		if err != nil {
			return columns, fmt.Errorf("RowGroup field %d: %w", header.ID, err)
		}
	}
}

func readI32List(c *compact.Cursor) ([]int32, error) {
	count, elementType, err := compact.ReadListHeader(c)
	if err != nil {
		return nil, err
	}
	if elementType != compact.TypeI32 {
		return nil, fmt.Errorf("expected i32 list, got wire type 0x%02x", elementType)
	}
	values := make([]int32, 0, count)
	for i := 0; i < count; i++ {
		value, err := compact.ReadI32(c)
		if err != nil {
			return values, err
		}
		values = append(values, value)
	}
	return values, nil
}

func readStringList(c *compact.Cursor) ([]string, error) {
	count, elementType, err := compact.ReadListHeader(c)
	if err != nil {
		return nil, err
	}
	if elementType != compact.TypeBinary {
		return nil, fmt.Errorf("expected string list, got wire type 0x%02x", elementType)
	}
	values := make([]string, 0, count)
	for i := 0; i < count; i++ {
		value, err := compact.ReadBinary(c, 1<<20)
		if err != nil {
			return values, err
		}
		values = append(values, string(value))
	}
	return values, nil
}

// DecodeFileMetaData decodes the tail FileMetaData subset required to map
// compression and offsets to pages. Unneeded schema and annotation structures
// are skipped without being retained.
func DecodeFileMetaData(c *compact.Cursor) (*Footer, error) {
	footer := &Footer{Columns: []FooterColumn{}}
	lastID := int32(0)
	for {
		header, err := compact.ReadFieldHeader(c, &lastID)
		if err != nil {
			return footer, err
		}
		if header.Stop {
			return footer, nil
		}
		switch header.ID {
		case 1:
			footer.Version, err = compact.ReadI32(c)
		case 2:
			err = compact.SkipList(c) // schema
		case 3:
			footer.NumRows, err = compact.ReadI64(c)
		case 4:
			count, elementType, listErr := compact.ReadListHeader(c)
			if listErr != nil {
				return footer, listErr
			}
			if elementType != compact.TypeStruct {
				return footer, fmt.Errorf("FileMetaData.row_groups has element type 0x%02x", elementType)
			}
			for i := 0; i < count; i++ {
				columns, decodeErr := decodeRowGroup(c, i)
				if decodeErr != nil {
					return footer, decodeErr
				}
				footer.Columns = append(footer.Columns, columns...)
			}
		case 5:
			err = compact.SkipList(c) // key_value_metadata
		case 6:
			_, err = compact.ReadBinary(c, 1<<20) // created_by
		case 7:
			err = compact.SkipList(c) // column_orders
		default:
			err = compact.SkipFieldValue(c, header.Type)
		}
		if err != nil {
			return footer, fmt.Errorf("FileMetaData field %d: %w", header.ID, err)
		}
	}
}

// DecodeOffsetIndex decodes OffsetIndex.page_locations.
func DecodeOffsetIndex(c *compact.Cursor) ([]PageLocation, error) {
	locations := []PageLocation{}
	lastID := int32(0)
	for {
		header, err := compact.ReadFieldHeader(c, &lastID)
		if err != nil {
			return locations, err
		}
		if header.Stop {
			return locations, nil
		}
		switch header.ID {
		case 1:
			count, elementType, listErr := compact.ReadListHeader(c)
			if listErr != nil {
				return locations, listErr
			}
			if elementType != compact.TypeStruct {
				return locations, fmt.Errorf("page_locations element type 0x%02x", elementType)
			}
			locations = make([]PageLocation, 0, count)
			for i := 0; i < count; i++ {
				location := PageLocation{}
				locationLast := int32(0)
				for {
					field, fieldErr := compact.ReadFieldHeader(c, &locationLast)
					if fieldErr != nil {
						return locations, fieldErr
					}
					if field.Stop {
						break
					}
					switch field.ID {
					case 1:
						location.Offset, fieldErr = compact.ReadI64(c)
					case 2:
						location.TotalPageSize, fieldErr = compact.ReadI32(c)
					case 3:
						location.FirstRowIndex, fieldErr = compact.ReadI64(c)
					default:
						fieldErr = compact.SkipFieldValue(c, field.Type)
					}
					if fieldErr != nil {
						return locations, fmt.Errorf("PageLocation field %d: %w", field.ID, fieldErr)
					}
				}
				locations = append(locations, location)
			}
		case 2:
			err = compact.SkipList(c) // histogram
		default:
			err = compact.SkipFieldValue(c, header.Type)
		}
		if err != nil {
			return locations, fmt.Errorf("OffsetIndex field %d: %w", header.ID, err)
		}
	}
}
