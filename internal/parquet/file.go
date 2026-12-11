package parquet

import (
	"encoding/binary"
	"fmt"
	"io"
	"os"

	"pagescan/internal/compact"
)

// Magic is the four-byte Parquet file marker.
const Magic = "PAR1"

// FileOptions controls footer-aware whole-file scanning.
type FileOptions struct {
	BufferSize int
	OnPage     func(Page) error
	// Stream keeps Report.Pages empty and delivers each completed, validated
	// page through OnPage. The scanner's I/O buffer remains fixed-size.
	Stream bool
}

// ScanFile reads the tail FileMetaData and scans every footer-described
// column chunk. It never reads the complete file into memory and skips page
// bodies using their declared sizes.
func ScanFile(path string, options FileOptions) (*Report, error) {
	file, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer file.Close()

	stat, err := file.Stat()
	if err != nil {
		return nil, err
	}
	size := stat.Size()

	report := &Report{
		FilePath: path,
		FileSize: size,
		Pages:    []Page{},
		Columns:  []ColumnReport{},
		OK:       true,
		Errors:   []string{},
		Warnings: []string{},
	}
	if options.BufferSize <= 0 {
		options.BufferSize = compact.DefaultBufferSize
	}
	report.Metrics.BufferBytes = options.BufferSize

	magic := make([]byte, 4)
	if _, err := file.ReadAt(magic, 0); err != nil {
		report.Errors = append(report.Errors, fmt.Sprintf("read leading magic: %v", err))
		report.OK = false
		return report, err
	}
	report.MagicOK = string(magic) == Magic
	if !report.MagicOK {
		report.Errors = append(report.Errors, "leading bytes are not PAR1")
		report.OK = false
	}

	if size < 12 {
		err := fmt.Errorf("file is too small for Parquet footer")
		report.Errors = append(report.Errors, err.Error())
		report.OK = false
		return report, err
	}

	tail := make([]byte, 8)
	if _, err := file.ReadAt(tail, size-8); err != nil {
		report.Errors = append(report.Errors, fmt.Sprintf("read trailing footer marker: %v", err))
		report.OK = false
		return report, err
	}
	if string(tail[4:8]) != Magic {
		report.Errors = append(report.Errors, "trailing bytes are not PAR1")
		report.OK = false
		return report, fmt.Errorf("invalid Parquet trailing magic")
	}

	footerLength := int64(binary.LittleEndian.Uint32(tail[:4]))
	if footerLength <= 0 || footerLength > size-12 {
		err := fmt.Errorf("invalid footer length %d", footerLength)
		report.Errors = append(report.Errors, err.Error())
		report.OK = false
		return report, err
	}
	footerOffset := size - 8 - footerLength
	report.FooterOffset = footerOffset
	report.FooterLength = footerLength
	report.Metrics.FooterBytes = footerLength

	footerSection := io.NewSectionReader(file, footerOffset, footerLength)
	footerCursor := compact.NewCursor(footerSection, options.BufferSize)
	footer, err := DecodeFileMetaData(footerCursor)
	report.Footer = footer
	if err != nil {
		report.Errors = append(report.Errors, fmt.Sprintf("decode FileMetaData: %v", err))
		report.OK = false
		return report, err
	}

	for _, column := range footer.Columns {
		columnReport := scanColumn(file, report, column, options)
		report.Columns = append(report.Columns, columnReport)
		if !columnReport.OK {
			report.OK = false
			report.Errors = append(report.Errors, columnReport.Errors...)
		}
	}

	return report, nil
}

func scanColumn(file *os.File, report *Report, column FooterColumn, options FileOptions) ColumnReport {
	columnReport := ColumnReport{
		RowGroupIndex: column.RowGroupIndex,
		ColumnIndex:   column.ColumnIndex,
		Path:          append([]string(nil), column.Path...),
		OK:            true,
		Errors:        []string{},
		Warnings:      []string{},
	}

	start := column.DataPageOffset
	if column.DictionaryPageOffset != nil && *column.DictionaryPageOffset > 0 {
		dictionaryStart := *column.DictionaryPageOffset
		if start == 0 || dictionaryStart < start {
			start = dictionaryStart
		}
	}
	if start < 4 {
		columnReport.OK = false
		columnReport.Errors = append(columnReport.Errors, fmt.Sprintf(
			"column %s has invalid first-page offset %d", formatPath(column.Path), start))
		return columnReport
	}

	regionLength := column.TotalCompressed
	if regionLength <= 0 {
		regionLength = report.FooterOffset - start
		columnReport.Warnings = append(columnReport.Warnings,
			"total_compressed_size is absent or zero; scanning to footer offset")
	}
	if start+regionLength > report.FileSize {
		columnReport.OK = false
		columnReport.Errors = append(columnReport.Errors, fmt.Sprintf(
			"column %s region [%d,%d) exceeds file size %d",
			formatPath(column.Path), start, start+regionLength, report.FileSize))
		return columnReport
	}

	columnReport.StartOffset = start
	columnReport.RegionLength = regionLength

	region := io.NewSectionReader(file, start, regionLength)

	pages, metrics, scanErr := ScanReader(region, ScanOptions{
		StartOffset: start,
		Codec:       column.Codec,
		CodecKnown:  column.Codec.Known(),
		BufferSize:  options.BufferSize,
		RegionEnd:   start + regionLength,
	})
	columnReport.ScannedBytes = metrics.BytesConsumed
	columnReport.Pages = len(pages)
	report.Metrics.BytesConsumed += metrics.BytesConsumed
	report.Metrics.Pages += len(pages)
	report.Metrics.ScannedRegions++

	pageBase := report.Metrics.Pages - len(pages)
	for i := range pages {
		pages[i].RowGroupIndex = column.RowGroupIndex
		pages[i].ColumnIndex = column.ColumnIndex
		pages[i].Index = pageBase + i
		if !options.Stream {
			report.Pages = append(report.Pages, pages[i])
		}
	}

	if scanErr != nil {
		columnReport.OK = false
		columnReport.Errors = append(columnReport.Errors, fmt.Sprintf("stream scan: %v", scanErr))
	}
	if metrics.BytesConsumed != regionLength {
		columnReport.OK = false
		columnReport.Errors = append(columnReport.Errors, fmt.Sprintf(
			"column consumed %d bytes but total_compressed_size is %d",
			metrics.BytesConsumed, regionLength))
	}

	previousEnd := start
	for i := range pages {
		page := &pages[i]
		if i == 0 && page.StreamOffset != start {
			columnReport.OK = false
			columnReport.Errors = append(columnReport.Errors, fmt.Sprintf(
				"first page offset %d does not match column start %d", page.StreamOffset, start))
		}
		if i > 0 && page.StreamOffset != previousEnd {
			columnReport.OK = false
			columnReport.Errors = append(columnReport.Errors, fmt.Sprintf(
				"page %d starts at %d but previous page body ends at %d",
				page.Index, page.StreamOffset, previousEnd))
		}
		if page.BodyOffset != page.StreamOffset+int64(page.HeaderLength) {
			columnReport.OK = false
			columnReport.Errors = append(columnReport.Errors, fmt.Sprintf(
				"page %d body offset arithmetic is inconsistent", page.Index))
		}
		if page.EndOffset != page.BodyOffset+int64(page.BodySize) {
			columnReport.OK = false
			columnReport.Errors = append(columnReport.Errors, fmt.Sprintf(
				"page %d end offset arithmetic is inconsistent", page.Index))
		}
		if page.EndOffset > start+regionLength {
			columnReport.OK = false
			columnReport.Errors = append(columnReport.Errors, fmt.Sprintf(
				"page %d body ends beyond column region", page.Index))
		}
		for _, message := range page.Errors {
			columnReport.Errors = append(columnReport.Errors, fmt.Sprintf("page %d: %s", page.Index, message))
		}
		for _, warning := range page.Warnings {
			columnReport.Warnings = append(columnReport.Warnings, fmt.Sprintf("page %d: %s", page.Index, warning))
		}
		if !page.Valid {
			columnReport.OK = false
		}
		previousEnd = page.EndOffset
	}

	validateFooterOffsets(column, pages, &columnReport)
	validateOffsetIndex(file, column, pages, &columnReport, options.BufferSize)

	if options.OnPage != nil {
		for i := range pages {
			if err := options.OnPage(pages[i]); err != nil {
				columnReport.OK = false
				columnReport.Errors = append(columnReport.Errors, fmt.Sprintf("page callback failed: %v", err))
				return columnReport
			}
		}
	}

	return columnReport
}

func validateFooterOffsets(column FooterColumn, pages []Page, report *ColumnReport) {
	firstByType := map[PageType]int{}
	for i := range pages {
		if _, exists := firstByType[pages[i].Type]; !exists {
			firstByType[pages[i].Type] = i
		}
	}

	if column.DictionaryPageOffset != nil && *column.DictionaryPageOffset > 0 {
		offset := *column.DictionaryPageOffset
		index, ok := firstByType[PageTypeDictionary]
		if !ok {
			report.OK = false
			report.Errors = append(report.Errors, "footer declares dictionary_page_offset but no dictionary page was scanned")
		} else if pages[index].StreamOffset != offset {
			report.OK = false
			report.Errors = append(report.Errors, fmt.Sprintf(
				"dictionary page offset scanned as %d but footer says %d",
				pages[index].StreamOffset, offset))
		}
		if len(pages) > 0 && pages[0].StreamOffset != offset && pages[0].Type == PageTypeDictionary {
			report.OK = false
			report.Errors = append(report.Errors, "dictionary page is not the first page in the column region")
		}
	}

	if column.DataPageOffset > 0 {
		dataIndex, ok := firstByType[PageTypeData]
		if !ok {
			dataIndex, ok = firstByType[PageTypeDataV2]
		}
		if !ok {
			report.OK = false
			report.Errors = append(report.Errors, "footer data_page_offset has no corresponding data page")
		} else if pages[dataIndex].StreamOffset != column.DataPageOffset {
			report.OK = false
			report.Errors = append(report.Errors, fmt.Sprintf(
				"data page offset scanned as %d but footer says %d",
				pages[dataIndex].StreamOffset, column.DataPageOffset))
		}
	}
}

func validateOffsetIndex(file *os.File, column FooterColumn, pages []Page, report *ColumnReport, bufferSize int) {
	if column.OffsetIndexOffset == nil || column.OffsetIndexLength == nil || *column.OffsetIndexLength <= 0 {
		return
	}
	offset := *column.OffsetIndexOffset
	length := int64(*column.OffsetIndexLength)
	if offset < 0 || length <= 0 || offset+length > 0x7fffffffffffffff {
		return
	}
	section := io.NewSectionReader(file, offset, length)
	cursor := compact.NewCursor(section, bufferSize)
	locations, err := DecodeOffsetIndex(cursor)
	if err != nil {
		report.OK = false
		report.Errors = append(report.Errors, fmt.Sprintf("decode OffsetIndex: %v", err))
		return
	}
	report.PageLocations = locations

	byOffset := make(map[int64]Page, len(pages))
	for i := range pages {
		byOffset[pages[i].StreamOffset] = pages[i]
	}
	for i, location := range locations {
		page, ok := byOffset[location.Offset]
		if !ok {
			report.OK = false
			report.Errors = append(report.Errors, fmt.Sprintf(
				"OffsetIndex location %d points to missing page offset %d", i, location.Offset))
			continue
		}
		if int64(location.TotalPageSize) != page.TotalPageSize {
			report.OK = false
			report.Errors = append(report.Errors, fmt.Sprintf(
				"OffsetIndex page at %d declares total size %d but header/body scan gives %d",
				location.Offset, location.TotalPageSize, page.TotalPageSize))
		}
	}
}

func formatPath(path []string) string {
	result := ""
	for i, part := range path {
		if i > 0 {
			result += "."
		}
		result += part
	}
	if result == "" {
		return "<unknown>"
	}
	return result
}
