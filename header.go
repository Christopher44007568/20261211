package dwarfline

import (
	"bytes"
	"encoding/binary"
	"errors"
	"io"
	"math"
	"path"
	"strings"
)

const (
	formString   uint64 = 0x08
	formData1    uint64 = 0x0b
	formData2    uint64 = 0x04
	formData4    uint64 = 0x05
	formData8    uint64 = 0x06
	formSData    uint64 = 0x0d
	formStrp     uint64 = 0x0e
	formUData    uint64 = 0x0f
	formBlock    uint64 = 0x09
	formData16   uint64 = 0x1e
	formLineStrp uint64 = 0x1f
	formStrx     uint64 = 0x1a
	formStrx1    uint64 = 0x25
	formStrx2    uint64 = 0x26
	formStrx3    uint64 = 0x27
	formStrx4    uint64 = 0x28
)

const (
	lnctPath           uint64 = 0x01
	lnctDirectoryIndex uint64 = 0x02
	lnctTimestamp      uint64 = 0x03
	lnctSize           uint64 = 0x04
	lnctMD5            uint64 = 0x05
)

type lnctFormat struct {
	contentType uint64
	form        uint64
}

type lnctValue struct {
	text   string
	num    uint64
	offset int64
}

func readUnitLength(c *cursor, opts Options) (length uint64, dwarf64 bool, width int, eof bool, err *ParseError) {
	start := c.Offset()
	raw, readErr := c.readSlice(4)
	if readErr != nil {
		partialLength := c.Offset() > start
		if c.data != nil && c.Offset() < int64(len(c.data)) {
			partialLength = true
		}
		if errors.Is(readErr, io.EOF) && !errors.Is(readErr, io.ErrUnexpectedEOF) && !partialLength {
			return 0, false, 0, true, nil
		}
		return 0, false, 0, false, truncationError(-1, start, "unit length")
	}
	first := opts.ByteOrder.Uint32(raw)
	if first == 0xffffffff {
		lengthStart := c.Offset()
		raw8, readErr := c.readSlice(8)
		if readErr != nil {
			return 0, true, 12, false, truncationError(-1, lengthStart, "64-bit unit length")
		}
		return opts.ByteOrder.Uint64(raw8), true, 12, false, nil
	}
	if first >= 0xfffffff0 {
		return 0, false, 4, false, newParseError(-1, start, ErrInvalidUnitLength,
			"reserved unit-length marker 0x%08x", first)
	}
	return uint64(first), false, 4, false, nil
}

func readULEB(c *cursor, unit int, what string) (uint64, int64, *ParseError) {
	value, start, err := c.readULEB128()
	if err != nil {
		if err == ErrLEBOverflow {
			return 0, start, newParseError(unit, start, ErrInvalidLEB128, "LEB128 value overflows uint64 while reading %s", what)
		}
		return 0, start, truncationError(unit, start, what)
	}
	return value, start, nil
}

func readSLEB(c *cursor, unit int, what string) (int64, int64, *ParseError) {
	value, start, err := c.readSLEB128()
	if err != nil {
		if err == ErrLEBOverflow {
			return 0, start, newParseError(unit, start, ErrInvalidLEB128, "signed LEB128 value overflows int64 while reading %s", what)
		}
		return 0, start, truncationError(unit, start, what)
	}
	return value, start, nil
}

func readFixedUint(c *cursor, unit int, n int, order binary.ByteOrder, what string) (uint64, int64, *ParseError) {
	start := c.Offset()
	value, err := c.readUint(n, order)
	if err != nil {
		return 0, start, truncationError(unit, start, what)
	}
	return value, start, nil
}

func readCStringField(c *cursor, unit int, what string) (string, int64, *ParseError) {
	value, start, err := c.readCString()
	if err != nil {
		return value, start, truncationError(unit, start, what)
	}
	return value, start, nil
}

func parseUnitHeader(c *cursor, unitIndex int, opts Options, unitStart int64,
	declaredLength uint64, lengthWidth int, dwarf64 bool) (*Unit, *lineState, *ParseError) {
	unit := &Unit{
		Index:      unitIndex,
		Offset:     unitStart,
		Length:     declaredLength,
		LengthSize: lengthWidth,
		DWARF64:    dwarf64,
		EndOffset:  unitStart + int64(lengthWidth) + int64(declaredLength),
	}
	if unit.EndOffset < unitStart {
		return nil, nil, newParseError(unitIndex, unitStart, ErrInvalidUnitLength, "unit length overflows offset")
	}
	unitEnd := unit.EndOffset

	versionOffset := c.Offset()
	versionValue, err := c.readUint(2, opts.ByteOrder)
	if err != nil {
		return nil, nil, truncationError(unitIndex, versionOffset, "DWARF version")
	}
	unit.Version = uint16(versionValue)
	if unit.Version < 2 || unit.Version > 5 {
		return nil, nil, newParseError(unitIndex, versionOffset, ErrUnsupportedVersion,
			"unsupported DWARF line-table version %d", unit.Version)
	}

	if unit.Version >= 5 {
		addressStart := c.Offset()
		addressSize, err := c.readByte()
		if err != nil {
			return nil, nil, truncationError(unitIndex, addressStart, "address size")
		}
		segmentStart := c.Offset()
		segmentSize, err := c.readByte()
		if err != nil {
			return nil, nil, truncationError(unitIndex, segmentStart, "segment selector size")
		}
		unit.AddressSize = int(addressSize)
		unit.SegmentSelectorSize = int(segmentSize)
		if addressSize != 0 && addressSize != 1 && addressSize != 2 && addressSize != 4 && addressSize != 8 {
			return nil, nil, newParseError(unitIndex, addressStart, ErrInvalidAddressSize,
				"unsupported address size %d", addressSize)
		}
	}

	unit.HeaderLengthOffset = c.Offset()
	var headerLength uint64
	if dwarf64 {
		value, _, parseErr := readFixedUint(c, unitIndex, 8, opts.ByteOrder, "header length")
		if parseErr != nil {
			return nil, nil, parseErr
		}
		headerLength = value
	} else {
		value, _, parseErr := readFixedUint(c, unitIndex, 4, opts.ByteOrder, "header length")
		if parseErr != nil {
			return nil, nil, parseErr
		}
		headerLength = value
	}
	unit.HeaderLength = headerLength
	afterHeaderLength := c.Offset()
	if headerLength > uint64(math.MaxInt64-int(afterHeaderLength)) {
		return nil, nil, newParseError(unitIndex, unit.HeaderLengthOffset, ErrInvalidHeaderLength, "header length too large")
	}
	headerEnd := afterHeaderLength + int64(headerLength)
	unit.HeaderEndOffset = headerEnd
	unit.ProgramOffset = headerEnd
	if headerEnd > unitEnd {
		return nil, nil, newParseError(unitIndex, unit.HeaderLengthOffset, ErrInvalidHeaderLength,
			"header ends at %d but unit ends at %d", headerEnd, unitEnd)
	}

	c.SetLimit(headerEnd)
	defer c.SetLimit(unitEnd)

	fieldOffset := c.Offset()
	minInstructionLength, err := c.readByte()
	if err != nil {
		return nil, nil, truncationError(unitIndex, fieldOffset, "minimum instruction length")
	}
	unit.MinimumInstructionLength = minInstructionLength
	if minInstructionLength == 0 {
		return nil, nil, newParseError(unitIndex, fieldOffset, ErrInvalidHeaderValue, "minimum instruction length must be non-zero")
	}

	if unit.Version >= 4 {
		fieldOffset = c.Offset()
		maxOps, err := c.readByte()
		if err != nil {
			return nil, nil, truncationError(unitIndex, fieldOffset, "maximum operations per instruction")
		}
		unit.MaximumOperationsPerInstruction = maxOps
		if maxOps == 0 {
			return nil, nil, newParseError(unitIndex, fieldOffset, ErrInvalidHeaderValue, "maximum operations per instruction must be non-zero")
		}
	} else {
		unit.MaximumOperationsPerInstruction = 1
	}

	fieldOffset = c.Offset()
	defaultIsStmt, err := c.readByte()
	if err != nil {
		return nil, nil, truncationError(unitIndex, fieldOffset, "default is_stmt")
	}
	unit.DefaultIsStmt = defaultIsStmt != 0

	fieldOffset = c.Offset()
	lineBaseByte, err := c.readByte()
	if err != nil {
		return nil, nil, truncationError(unitIndex, fieldOffset, "line base")
	}
	unit.LineBase = int8(lineBaseByte)

	fieldOffset = c.Offset()
	lineRange, err := c.readByte()
	if err != nil {
		return nil, nil, truncationError(unitIndex, fieldOffset, "line range")
	}
	unit.LineRange = lineRange
	if lineRange == 0 {
		return nil, nil, newParseError(unitIndex, fieldOffset, ErrInvalidHeaderValue, "line range must be non-zero")
	}

	fieldOffset = c.Offset()
	opcodeBase, err := c.readByte()
	if err != nil {
		return nil, nil, truncationError(unitIndex, fieldOffset, "opcode base")
	}
	unit.OpcodeBase = opcodeBase
	if opcodeBase < 2 {
		return nil, nil, newParseError(unitIndex, fieldOffset, ErrInvalidOpcodeLength, "opcode base must include DW_LNS_copy")
	}

	unit.StandardOpcodeLengths = make([]int, opcodeBase)
	for opcode := 1; opcode < int(opcodeBase); opcode++ {
		lengthOffset := c.Offset()
		lengthByte, err := c.readByte()
		if err != nil {
			return nil, nil, truncationError(unitIndex, lengthOffset, "standard opcode length")
		}
		unit.StandardOpcodeLengths[opcode] = int(lengthByte)
	}

	if unit.Version < 5 {
		if parseErr := parseLegacyTables(c, unit, opts); parseErr != nil {
			return nil, nil, parseErr
		}
	} else {
		if parseErr := parseDWARF5Tables(c, unit, opts); parseErr != nil {
			return nil, nil, parseErr
		}
	}

	if c.Offset() > headerEnd {
		return nil, nil, newParseError(unitIndex, headerEnd, ErrInvalidHeaderLength, "file table extends past header end")
	}

	state := newLineState(unit)
	return unit, state, nil
}

func parseLegacyTables(c *cursor, unit *Unit, opts Options) *ParseError {
	unit.DirectoryIndexBase = 0
	unit.FileIndexBase = 1
	unit.Directories = []*Directory{{Index: 0, Name: opts.CompilationDirectory}}

	for {
		name, _, parseErr := readCStringField(c, unit.Index, "include directory")
		if parseErr != nil {
			return parseErr
		}
		if name == "" {
			break
		}
		if opts.CompilationDirectory != "" && !isDWARFAbsolutePath(name) {
			name = joinDWARFPath(opts.CompilationDirectory, name)
		}
		unit.Directories = append(unit.Directories, &Directory{Index: len(unit.Directories), Name: name})
	}

	unit.Files = []*File{{Index: 0}}
	for {
		file, done, parseErr := readLegacyFileEntry(c, unit, opts, false)
		if parseErr != nil {
			return parseErr
		}
		if done {
			break
		}
		unit.Files = append(unit.Files, file)
	}
	return nil
}

func readLegacyFileEntry(c *cursor, unit *Unit, opts Options, dynamic bool) (*File, bool, *ParseError) {
	name, _, parseErr := readCStringField(c, unit.Index, "file name")
	if parseErr != nil {
		return nil, false, parseErr
	}
	if name == "" {
		return nil, true, nil
	}

	directoryIndexValue, directoryOffset, parseErr := readULEB(c, unit.Index, "file directory index")
	if parseErr != nil {
		return nil, false, parseErr
	}
	lastModified, _, parseErr := readULEB(c, unit.Index, "file last modification time")
	if parseErr != nil {
		return nil, false, parseErr
	}
	fileLength, _, parseErr := readULEB(c, unit.Index, "file length")
	if parseErr != nil {
		return nil, false, parseErr
	}

	index := len(unit.Files)
	if dynamic {
		index = -1 // Caller assigns the appended index.
	}
	file := &File{
		Index:            index,
		Name:             name,
		DirectoryIndex:   int(directoryIndexValue),
		LastModified:     lastModified,
		Length:           fileLength,
		DynamicallyAdded: dynamic,
	}
	if resolveErr := resolveFilePath(file, unit.Directories, !opts.AllowUnresolvedReferences, unit.Index, directoryOffset); resolveErr != nil {
		return nil, false, resolveErr
	}
	return file, false, nil
}

func parseDWARF5Tables(c *cursor, unit *Unit, opts Options) *ParseError {
	unit.DirectoryIndexBase = 0
	unit.FileIndexBase = 0

	directoryFormats, parseErr := readLNCTFormat(c, unit.Index)
	if parseErr != nil {
		return parseErr
	}
	directoryCount, _, parseErr := readULEB(c, unit.Index, "directory count")
	if parseErr != nil {
		return parseErr
	}
	if directoryCount > uint64(math.MaxInt64) {
		return newParseError(unit.Index, c.Offset(), ErrInvalidHeaderValue, "directory count too large")
	}
	unit.Directories = make([]*Directory, 0, int(directoryCount))
	for i := uint64(0); i < directoryCount; i++ {
		values, parseErr := readLNCTEntry(c, unit.Index, directoryFormats, opts, unit.DWARF64)
		if parseErr != nil {
			return parseErr
		}
		directory := &Directory{Index: int(i)}
		if value, ok := values[lnctPath]; ok {
			directory.Name = value.text
		}
		if opts.CompilationDirectory != "" && directory.Name != "" && !isDWARFAbsolutePath(directory.Name) {
			directory.Name = joinDWARFPath(opts.CompilationDirectory, directory.Name)
		}
		unit.Directories = append(unit.Directories, directory)
	}

	fileFormats, parseErr := readLNCTFormat(c, unit.Index)
	if parseErr != nil {
		return parseErr
	}
	fileCount, _, parseErr := readULEB(c, unit.Index, "file count")
	if parseErr != nil {
		return parseErr
	}
	if fileCount > uint64(math.MaxInt64) {
		return newParseError(unit.Index, c.Offset(), ErrInvalidHeaderValue, "file count too large")
	}
	unit.Files = make([]*File, 0, int(fileCount))
	for i := uint64(0); i < fileCount; i++ {
		values, parseErr := readLNCTEntry(c, unit.Index, fileFormats, opts, unit.DWARF64)
		if parseErr != nil {
			return parseErr
		}
		file := &File{Index: int(i)}
		if value, ok := values[lnctPath]; ok {
			file.Name = value.text
		}
		if value, ok := values[lnctDirectoryIndex]; ok {
			file.DirectoryIndex = int(value.num)
		}
		if value, ok := values[lnctTimestamp]; ok {
			file.LastModified = value.num
		}
		if value, ok := values[lnctSize]; ok {
			file.Length = value.num
		}
		directoryOffset := c.Offset()
		if directoryValue, ok := values[lnctDirectoryIndex]; ok {
			directoryOffset = directoryValue.offset
		}
		if file.DirectoryIndex >= len(unit.Directories) {
			if !opts.AllowUnresolvedReferences && !isDWARFAbsolutePath(file.Name) {
				return newParseError(unit.Index, directoryOffset, ErrInvalidDirectoryIndex,
					"file %d references directory %d but table has %d entries", i, file.DirectoryIndex, len(unit.Directories))
			}
		} else {
			file.Path = joinDWARFPath(unit.Directories[file.DirectoryIndex].Name, file.Name)
		}
		if file.Path == "" {
			file.Path = file.Name
		}
		unit.Files = append(unit.Files, file)
	}
	return nil
}

func readLNCTFormat(c *cursor, unit int) ([]lnctFormat, *ParseError) {
	countOffset := c.Offset()
	count, err := c.readByte()
	if err != nil {
		return nil, truncationError(unit, countOffset, "LNCT format count")
	}
	formats := make([]lnctFormat, 0, count)
	for i := 0; i < int(count); i++ {
		contentType, contentOffset, parseErr := readULEB(c, unit, "LNCT content type")
		if parseErr != nil {
			return nil, parseErr
		}
		form, formOffset, parseErr := readULEB(c, unit, "LNCT form")
		if parseErr != nil {
			return nil, parseErr
		}
		if form > math.MaxUint32 {
			return nil, newParseError(unit, formOffset, ErrUnsupportedForm, "form code %d is too large", form)
		}
		_ = contentOffset
		formats = append(formats, lnctFormat{contentType: contentType, form: form})
	}
	return formats, nil
}

func readLNCTEntry(c *cursor, unit int, formats []lnctFormat, opts Options, dwarf64 bool) (map[uint64]lnctValue, *ParseError) {
	values := make(map[uint64]lnctValue, len(formats))
	for _, format := range formats {
		value, parseErr := readFormValue(c, unit, format.form, opts, dwarf64)
		if parseErr != nil {
			return nil, parseErr
		}
		values[format.contentType] = value
	}
	return values, nil
}

func readFormValue(c *cursor, unit int, form uint64, opts Options, dwarf64 bool) (lnctValue, *ParseError) {
	fieldStart := c.Offset()
	switch form {
	case formString:
		text, _, parseErr := readCStringField(c, unit, "DW_FORM_string value")
		if parseErr != nil {
			return lnctValue{}, parseErr
		}
		return lnctValue{text: text, offset: fieldStart}, nil
	case formLineStrp, formStrp:
		width := 4
		if dwarf64 {
			width = 8
		}
		offset, _, parseErr := readFixedUint(c, unit, width, opts.ByteOrder, "string table offset")
		if parseErr != nil {
			return lnctValue{}, parseErr
		}
		table := opts.DebugLineStr
		tableName := ".debug_line_str"
		if form == formStrp {
			table = opts.DebugStr
			tableName = ".debug_str"
		}
		text, ok := stringAtOffset(table, offset)
		if !ok {
			code := ErrMissingStringTable
			message := "DWARF 5 line table references %s but no string table was supplied"
			if table != nil {
				code = ErrInvalidHeaderValue
				message = "%s offset %d is out of range"
			}
			return lnctValue{}, newParseError(unit, fieldStart, code, message, tableName, offset)
		}
		return lnctValue{text: text, offset: fieldStart}, nil
	case formData1:
		value, _, parseErr := readFixedUint(c, unit, 1, opts.ByteOrder, "data1 value")
		return lnctValue{num: value, offset: fieldStart}, parseErr
	case formData2:
		value, _, parseErr := readFixedUint(c, unit, 2, opts.ByteOrder, "data2 value")
		return lnctValue{num: value, offset: fieldStart}, parseErr
	case formData4:
		value, _, parseErr := readFixedUint(c, unit, 4, opts.ByteOrder, "data4 value")
		return lnctValue{num: value, offset: fieldStart}, parseErr
	case formData8:
		value, _, parseErr := readFixedUint(c, unit, 8, opts.ByteOrder, "data8 value")
		return lnctValue{num: value, offset: fieldStart}, parseErr
	case formUData:
		value, _, parseErr := readULEB(c, unit, "ULEB data value")
		return lnctValue{num: value, offset: fieldStart}, parseErr
	case formSData:
		value, _, parseErr := readSLEB(c, unit, "signed data value")
		return lnctValue{num: uint64(value), offset: fieldStart}, parseErr
	case formBlock:
		length, lengthOffset, parseErr := readULEB(c, unit, "block length")
		if parseErr != nil {
			return lnctValue{}, parseErr
		}
		if err := c.skip(int64(length)); err != nil {
			return lnctValue{}, truncationError(unit, lengthOffset, "block payload")
		}
		return lnctValue{}, nil
	case formData16:
		if err := c.skip(16); err != nil {
			return lnctValue{}, truncationError(unit, fieldStart, "data16 value")
		}
		return lnctValue{}, nil
	case formStrx, formStrx1, formStrx2, formStrx3, formStrx4:
		// Indexed strings require the separate .debug_str_offsets table.
		// Consume the index so the surrounding header remains bounded, but
		// leave the textual field empty when no resolver is available.
		widths := map[uint64]int{formStrx: 0, formStrx1: 1, formStrx2: 2, formStrx3: 3, formStrx4: 4}
		width := widths[form]
		if width == 0 {
			_, _, parseErr := readULEB(c, unit, "strx index")
			return lnctValue{}, parseErr
		}
		_, _, parseErr := readFixedUint(c, unit, width, opts.ByteOrder, "strx index")
		return lnctValue{}, parseErr
	default:
		return lnctValue{}, newParseError(unit, fieldStart, ErrUnsupportedForm, "unsupported line-table form code 0x%x", form)
	}
}

func stringAtOffset(table []byte, offset uint64) (string, bool) {
	if table == nil || offset >= uint64(len(table)) {
		return "", false
	}
	relative := bytes.IndexByte(table[offset:], 0)
	if relative < 0 {
		return "", false
	}
	return string(table[offset : offset+uint64(relative)]), true
}

func resolveFilePath(file *File, directories []*Directory, strict bool, unit int, directoryOffset int64) *ParseError {
	if file.DirectoryIndex >= len(directories) {
		if strict && !isDWARFAbsolutePath(file.Name) {
			return newParseError(unit, directoryOffset, ErrInvalidDirectoryIndex,
				"file %q references directory %d but table has %d entries",
				file.Name, file.DirectoryIndex, len(directories))
		}
		file.Path = file.Name
		return nil
	}
	directory := directories[file.DirectoryIndex]
	if directory == nil || directory.Name == "" {
		file.Path = file.Name
		return nil
	}
	file.Path = joinDWARFPath(directory.Name, file.Name)
	return nil
}

func isDWARFAbsolutePath(value string) bool {
	if strings.HasPrefix(value, "/") || strings.HasPrefix(value, `\\`) {
		return true
	}
	if len(value) >= 3 && value[1] == ':' && (value[2] == '/' || value[2] == '\\') {
		return true
	}
	return false
}

func joinDWARFPath(directory, name string) string {
	if isDWARFAbsolutePath(name) {
		return name
	}
	if directory == "" {
		return name
	}
	if strings.ContainsAny(directory+name, `\`) {
		return strings.TrimRight(directory, `\`) + `\` + strings.TrimLeft(name, `\`)
	}
	return path.Join(directory, name)
}
