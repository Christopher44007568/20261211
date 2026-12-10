package dwarfline

import (
	"io"
	"math"
)

// ParseBytes parses one or more concatenated DWARF line-program units from a
// complete in-memory stream. Structural failures are returned in Report.Error
// together with all records emitted before the first bad offset.
func ParseBytes(data []byte) *Report {
	return ParseBytesWithOptions(data, Options{})
}

// ParseBytesWithOptions is the option-bearing form of ParseBytes.
func ParseBytesWithOptions(data []byte, options Options) *Report {
	return parseCursor(newBytesCursor(data), options)
}

// ParseReader parses a stream without requiring the caller to assemble it.
// The cursor uses a small internal buffer, but the logical parser and absolute
// offsets are identical to ParseBytes. Feeding the same bytes through chunked
// readers with any boundary size produces the same report.
func ParseReader(reader io.Reader) (*Report, error) {
	report := ParseReaderWithOptions(reader, Options{})
	return report, reportError(report)
}

func reportError(report *Report) error {
	if report == nil || report.Error == nil {
		return nil
	}
	return report.Error
}

// ParseReaderWithOptions is the option-bearing form of ParseReader.
func ParseReaderWithOptions(reader io.Reader, options Options) *Report {
	return parseCursor(newReaderCursor(reader), options)
}

func parseCursor(c *cursor, options Options) *Report {
	options = defaultOptions(options)
	report := &Report{
		Format: "dwarf-line-stream/v1",
		Endian: options.ByteOrder.String(),
		Units:  []*Unit{},
	}
	rows := &recordBuffer{}
	defer func() {
		report.Records = rows.flatten()
	}()

	unitIndex := 0
	for {
		c.ClearLimit()
		unitStart := c.Offset()
		length, dwarf64, lengthWidth, cleanEOF, parseErr := readUnitLength(c, options)
		if parseErr != nil {
			parseErr.Unit = unitIndex
			report.Error = parseErr
			report.BytesConsumed = c.Offset()
			return report
		}
		if cleanEOF {
			break
		}

		if length > uint64(math.MaxInt64)-uint64(unitStart)-uint64(lengthWidth) {
			report.Error = newParseError(unitIndex, unitStart, ErrInvalidUnitLength, "unit length overflows input offset")
			report.BytesConsumed = c.Offset()
			return report
		}
		unitEnd := unitStart + int64(lengthWidth) + int64(length)
		c.SetLimit(unitEnd)

		unitOptions := options
		if compilationDirectory, ok := options.CompilationDirectoryByOffset[unitStart]; ok {
			unitOptions.CompilationDirectory = compilationDirectory
		}
		unit, state, headerErr := parseUnitHeader(c, unitIndex, unitOptions, unitStart, length, lengthWidth, dwarf64)
		if headerErr != nil {
			headerErr.Unit = unitIndex
			report.Error = headerErr
			report.BytesConsumed = c.Offset()
			return report
		}

		if programErr := runProgram(c, unit, state, unitOptions, rows); programErr != nil {
			programErr.Unit = unitIndex
			report.Units = append(report.Units, unit)
			report.Error = programErr
			report.BytesConsumed = c.Offset()
			return report
		}

		if c.Offset() < unitEnd {
			if skipErr := c.skipTo(unitEnd); skipErr != nil {
				report.Error = truncationError(unitIndex, c.Offset(), "unit trailing bytes")
				report.BytesConsumed = c.Offset()
				return report
			}
		}

		report.Units = append(report.Units, unit)
		unitIndex++
	}

	report.BytesConsumed = c.Offset()
	return report
}
