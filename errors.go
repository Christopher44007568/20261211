package dwarfline

import (
	"errors"
	"fmt"
)

// ErrorCode is a stable machine-readable classification for the first parse
// failure. Offset is always a zero-based byte offset in the complete input
// stream, independent of the chunk sizes used to feed the parser.
type ErrorCode string

const (
	ErrTruncated             ErrorCode = "truncated_input"
	ErrInvalidUnitLength     ErrorCode = "invalid_unit_length"
	ErrUnsupportedVersion    ErrorCode = "unsupported_dwarf_version"
	ErrInvalidHeaderLength   ErrorCode = "invalid_header_length"
	ErrInvalidHeaderValue    ErrorCode = "invalid_header_value"
	ErrInvalidOpcodeLength   ErrorCode = "invalid_opcode_length"
	ErrInvalidLEB128         ErrorCode = "invalid_leb128"
	ErrInvalidExtendedOpcode ErrorCode = "invalid_extended_opcode"
	ErrInvalidAddressSize    ErrorCode = "invalid_address_size"
	ErrInvalidFileIndex      ErrorCode = "invalid_file_index"
	ErrInvalidDirectoryIndex ErrorCode = "invalid_directory_index"
	ErrMissingStringTable    ErrorCode = "missing_string_table"
	ErrUnsupportedForm       ErrorCode = "unsupported_line_string_form"
)

// ParseError describes the first structural failure encountered while reading
// a DWARF line stream. Parsing stops at this error, but Report still contains
// every complete record emitted before the failure.
type ParseError struct {
	Code    ErrorCode `json:"code"`
	Offset  int64     `json:"offset"`
	Unit    int       `json:"unit"`
	Message string    `json:"message"`
}

func (e *ParseError) Error() string {
	return fmt.Sprintf("dwarfline: %s at offset %d (unit %d): %s", e.Code, e.Offset, e.Unit, e.Message)
}

// AsParseError returns the ParseError contained in err, if any.
func AsParseError(err error) (*ParseError, bool) {
	var parseErr *ParseError
	if errors.As(err, &parseErr) {
		return parseErr, true
	}
	return nil, false
}

func newParseError(unit int, offset int64, code ErrorCode, format string, args ...any) *ParseError {
	return &ParseError{
		Code:    code,
		Offset:  offset,
		Unit:    unit,
		Message: fmt.Sprintf(format, args...),
	}
}

func truncationError(unit int, offset int64, what string) *ParseError {
	return newParseError(unit, offset, ErrTruncated, "input ended while reading %s", what)
}
