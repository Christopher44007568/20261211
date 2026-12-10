package dwarfline

import "encoding/binary"

// Options controls parsing of raw DWARF line-number section streams. The
// defaults match a little-endian 64-bit ELF target. String tables are only
// needed for DWARF 5 forms that reference .debug_str or .debug_line_str.
type Options struct {
	ByteOrder            binary.ByteOrder
	CompilationDirectory string
	DebugStr             []byte
	DebugLineStr         []byte

	// CompilationDirectoryByOffset maps a unit's absolute offset in the raw
	// stream to the CU DW_AT_comp_dir. ELF entry points populate it from
	// debug/dwarf. A single CompilationDirectory applies to every unit.
	CompilationDirectoryByOffset map[int64]string

	// AllowUnresolvedReferences keeps parsing when a file or directory index
	// is outside its table. The default rejects such references at the operand
	// or table field offset.
	AllowUnresolvedReferences bool
}

func defaultOptions(opts Options) Options {
	if opts.ByteOrder == nil {
		opts.ByteOrder = binary.LittleEndian
	}
	return opts
}

// Report is the complete result for one concatenated input stream. Records is
// the compact flattened address table across all compilation units. Units
// retains per-CU headers and source tables needed to resolve file numbers.
type Report struct {
	Format        string      `json:"format"`
	Endian        string      `json:"endian"`
	Units         []*Unit     `json:"units"`
	Records       []Record    `json:"records"`
	Error         *ParseError `json:"error,omitempty"`
	BytesConsumed int64       `json:"bytes_consumed"`
}

// Unit is one DWARF line-number program unit. A raw stream may contain several
// consecutive units, and each unit has an independent header and state.
type Unit struct {
	Index                           int          `json:"index"`
	Offset                          int64        `json:"offset"`
	Length                          uint64       `json:"length"`
	LengthSize                      int          `json:"length_size"`
	DWARF64                         bool         `json:"dwarf64"`
	Version                         uint16       `json:"version"`
	AddressSize                     int          `json:"address_size,omitempty"`
	SegmentSelectorSize             int          `json:"segment_selector_size,omitempty"`
	HeaderLength                    uint64       `json:"header_length"`
	HeaderLengthOffset              int64        `json:"header_length_offset"`
	HeaderEndOffset                 int64        `json:"header_end_offset"`
	ProgramOffset                   int64        `json:"program_offset"`
	EndOffset                       int64        `json:"end_offset"`
	MinimumInstructionLength        uint8        `json:"minimum_instruction_length"`
	MaximumOperationsPerInstruction uint8        `json:"maximum_operations_per_instruction"`
	DefaultIsStmt                   bool         `json:"default_is_stmt"`
	LineBase                        int8         `json:"line_base"`
	LineRange                       uint8        `json:"line_range"`
	OpcodeBase                      uint8        `json:"opcode_base"`
	StandardOpcodeLengths           []int        `json:"standard_opcode_lengths"`
	DirectoryIndexBase              int          `json:"directory_index_base"`
	FileIndexBase                   int          `json:"file_index_base"`
	RecordCount                     int          `json:"record_count"`
	Directories                     []*Directory `json:"directories"`
	Files                           []*File      `json:"files"`
}

// Directory is one entry in a line-table directory list.
type Directory struct {
	Index int    `json:"index"`
	Name  string `json:"name"`
}

// File is one source-file table entry. Index uses the same numbering as the
// DW_LNS_set_file operand for the unit's DWARF version.
type File struct {
	Index            int    `json:"index"`
	Name             string `json:"name"`
	DirectoryIndex   int    `json:"directory_index"`
	Path             string `json:"path"`
	LastModified     uint64 `json:"last_modified,omitempty"`
	Length           uint64 `json:"length,omitempty"`
	DynamicallyAdded bool   `json:"dynamically_added,omitempty"`
}

// Record is one compact emitted line-table row. Source file text is resolved
// through Report.FileFor using Unit and FileIndex. EndSequence marks the row
// emitted by DW_LNE_end_sequence.
type Record struct {
	Unit           int    `json:"unit"`
	Sequence       int    `json:"sequence"`
	Offset         int64  `json:"offset"`
	Address        uint64 `json:"address"`
	OperationIndex int    `json:"operation_index"`
	Line           int64  `json:"line"`
	Column         int64  `json:"column"`
	FileIndex      int    `json:"file_index"`
	IsStatement    bool   `json:"is_statement"`
	BasicBlock     bool   `json:"basic_block,omitempty"`
	PrologueEnd    bool   `json:"prologue_end,omitempty"`
	EpilogueBegin  bool   `json:"epilogue_begin,omitempty"`
	ISA            int    `json:"isa,omitempty"`
	Discriminator  uint64 `json:"discriminator,omitempty"`
	EndSequence    bool   `json:"end_sequence,omitempty"`
}

// FileFor returns the source-table entry referenced by a record.
func (r *Report) FileFor(record Record) *File {
	if r == nil || record.Unit < 0 || record.Unit >= len(r.Units) {
		return nil
	}
	unit := r.Units[record.Unit]
	if unit == nil || record.FileIndex < 0 || record.FileIndex >= len(unit.Files) {
		return nil
	}
	return unit.Files[record.FileIndex]
}

// SourceName returns the table's raw file name for a record.
func (r *Report) SourceName(record Record) string {
	file := r.FileFor(record)
	if file == nil {
		return ""
	}
	return file.Name
}

// SourcePath returns the best-effort resolved source path for a record.
func (r *Report) SourcePath(record Record) string {
	file := r.FileFor(record)
	if file == nil {
		return ""
	}
	if file.Path != "" {
		return file.Path
	}
	return file.Name
}

// Kind returns "end_sequence" for terminal rows and "row" otherwise.
func (record Record) Kind() string {
	if record.EndSequence {
		return "end_sequence"
	}
	return "row"
}

// TableSignature is the canonical value used by equivalence tests and the
// benchmark. It includes every field the prompt says must remain stable.
type TableSignature struct {
	RecordCount int               `json:"record_count"`
	Records     []RecordSignature `json:"records"`
	Error       *ParseError       `json:"error,omitempty"`
}

type RecordSignature struct {
	Unit        int    `json:"unit"`
	Sequence    int    `json:"sequence"`
	Kind        string `json:"kind"`
	Offset      int64  `json:"offset"`
	Address     uint64 `json:"address"`
	Line        int64  `json:"line"`
	Column      int64  `json:"column"`
	FileIndex   int    `json:"file_index"`
	File        string `json:"file"`
	Path        string `json:"path"`
	EndSequence bool   `json:"end_sequence"`
}

func (r *Report) Signature() TableSignature {
	sig := TableSignature{RecordCount: len(r.Records), Error: r.Error}
	for _, record := range r.Records {
		sig.Records = append(sig.Records, RecordSignature{
			Unit:        record.Unit,
			Sequence:    record.Sequence,
			Kind:        record.Kind(),
			Offset:      record.Offset,
			Address:     record.Address,
			Line:        record.Line,
			Column:      record.Column,
			FileIndex:   record.FileIndex,
			File:        r.SourceName(record),
			Path:        r.SourcePath(record),
			EndSequence: record.EndSequence,
		})
	}
	return sig
}
