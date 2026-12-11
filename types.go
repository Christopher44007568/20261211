package machoslice

import "fmt"

const ContractVersion = 1

// Magic values are the canonical numeric Mach-O and fat-header constants.
// The parser also accepts the byte-swapped on-disk representations.
const (
	MagicMachO32 uint32 = 0xfeedface
	MagicMachO64 uint32 = 0xfeedfacf
	MagicFat32   uint32 = 0xcafebabe
	MagicFat64   uint32 = 0xcafebabf

	// MagicFatCIGAM32 and MagicFatCIGAM64 are the big-endian readings of
	// little-endian fat headers. The stream detector handles both readings.
	MagicFatCIGAM32 uint32 = 0xbebafeca
	MagicFatCIGAM64 uint32 = 0xbfbafeca

	CPUArch64 uint32 = 0x01000000
)

type ByteOrder string

const (
	ByteOrderBigEndian    ByteOrder = "big-endian"
	ByteOrderLittleEndian ByteOrder = "little-endian"
)

type ContainerKind string

const (
	ContainerUnknown ContainerKind = "unknown"
	ContainerThin32  ContainerKind = "thin-macho-32"
	ContainerThin64  ContainerKind = "thin-macho-64"
	ContainerFat32   ContainerKind = "fat-macho-32"
	ContainerFat64   ContainerKind = "fat-macho-64"
)

type ErrorCode string

const (
	ErrInvalidMagic        ErrorCode = "invalid_magic"
	ErrTruncatedMagic      ErrorCode = "truncated_magic"
	ErrTruncatedMachHeader ErrorCode = "truncated_mach_header"
	ErrTruncatedFatHeader  ErrorCode = "truncated_fat_header"
	ErrEmptyFatTable       ErrorCode = "empty_fat_table"
	ErrTruncatedFatArch    ErrorCode = "truncated_fat_arch"
	ErrSliceOutOfBounds    ErrorCode = "slice_out_of_bounds"
)

type SliceStatus string

const (
	SliceConfirmed      SliceStatus = "confirmed"
	SliceUnknownArch    SliceStatus = "unknown_architecture"
	SliceOutOfBounds    SliceStatus = "out_of_bounds"
	SliceTruncatedTable SliceStatus = "truncated_table_entry"
)

// ParseError is an absolute offset in the complete input byte stream.
// Offset points at the detected corruption or field value. StructureOffset
// identifies the beginning of the containing header or table record.
type ParseError struct {
	Code            ErrorCode `json:"code"`
	Offset          int64     `json:"offset"`
	StructureOffset int64     `json:"structure_offset,omitempty"`
	Field           string    `json:"field,omitempty"`
	Message         string    `json:"message"`
	Expected        string    `json:"expected,omitempty"`
	Actual          string    `json:"actual,omitempty"`
	SliceIndex      *int      `json:"slice_index,omitempty"`
}

func (e *ParseError) Error() string {
	if e == nil {
		return "machoslice: nil parse error"
	}
	if e.Field != "" {
		return fmt.Sprintf("machoslice: %s at offset %d field %s: %s", e.Code, e.Offset, e.Field, e.Message)
	}
	return fmt.Sprintf("machoslice: %s at offset %d: %s", e.Code, e.Offset, e.Message)
}

// Architecture is one architecture entry in the order represented by the
// container. Unknown CPU types are retained with Known=false.
type Architecture struct {
	Index            int       `json:"index"`
	Name             string    `json:"name"`
	CpuType          uint32    `json:"cpu_type"`
	CpuSubtype       uint32    `json:"cpu_subtype"`
	Bits             int       `json:"bits"`
	ByteOrder        ByteOrder `json:"byte_order"`
	Known            bool      `json:"known"`
	SliceIndex       int       `json:"slice_index"`
	HeaderOffset     int64     `json:"header_offset"`
	MachHeaderOffset int64     `json:"mach_header_offset"`
	Magic            uint32    `json:"magic"`
}

// Slice is a half-open byte interval [Offset, End). For a thin Mach-O file
// the interval is the complete input. For a fat container it comes from the
// corresponding fat_arch or fat_arch_64 record.
type Slice struct {
	Index             int         `json:"index"`
	ArchitectureIndex int         `json:"architecture_index"`
	Name              string      `json:"name"`
	CpuType           uint32      `json:"cpu_type"`
	CpuSubtype        uint32      `json:"cpu_subtype"`
	Bits              int         `json:"bits"`
	ByteOrder         ByteOrder   `json:"byte_order"`
	HeaderKind        string      `json:"header_kind"`
	TableOffset       int64       `json:"table_offset"`
	Offset            uint64      `json:"offset"`
	Size              uint64      `json:"size"`
	End               uint64      `json:"end"`
	Alignment         uint32      `json:"alignment"`
	Reserved          uint32      `json:"reserved,omitempty"`
	InBounds          bool        `json:"in_bounds"`
	Status            SliceStatus `json:"status"`
	Overlaps          []int       `json:"overlaps"`
}

type OverlapRelation string

const (
	OverlapPartial     OverlapRelation = "partial_overlap"
	OverlapIdentical   OverlapRelation = "identical"
	OverlapContainsB   OverlapRelation = "contains"
	OverlapContainedBy OverlapRelation = "contained_by"
)

type Overlap struct {
	A        int             `json:"a"`
	B        int             `json:"b"`
	Start    uint64          `json:"start"`
	End      uint64          `json:"end"`
	Bytes    uint64          `json:"bytes"`
	Relation OverlapRelation `json:"relation"`
}

// Report is the deterministic result shared by whole-file and chunked feeds.
type Report struct {
	ContractVersion   int            `json:"contract_version"`
	Container         ContainerKind  `json:"container"`
	ByteOrder         ByteOrder      `json:"byte_order,omitempty"`
	InputSize         int64          `json:"input_size"`
	Truncated         bool           `json:"truncated"`
	ArchitectureOrder []string       `json:"architecture_order"`
	Architectures     []Architecture `json:"architectures"`
	Slices            []Slice        `json:"slices"`
	Overlaps          []Overlap      `json:"overlaps"`
	FirstError        *ParseError    `json:"first_error,omitempty"`
	Errors            []ParseError   `json:"errors"`
}

// CPUName returns the established Mach-O CPU name when known and a stable
// numeric name otherwise. The raw CPU type remains available in the report.
func CPUName(cpuType uint32) string {
	switch cpuType {
	case 6:
		return "m68k"
	case 7:
		return "i386"
	case 7 | CPUArch64:
		return "x86_64"
	case 8:
		return "mips"
	case 8 | CPUArch64:
		return "mips64"
	case 11:
		return "hppa"
	case 12:
		return "arm"
	case 12 | CPUArch64:
		return "arm64"
	case 14:
		return "sparc"
	case 14 | CPUArch64:
		return "sparc64"
	case 15:
		return "riscv32"
	case 15 | CPUArch64:
		return "riscv64"
	case 18:
		return "ppc"
	case 18 | CPUArch64:
		return "ppc64"
	default:
		return fmt.Sprintf("unknown_0x%08x", cpuType)
	}
}

func CPUKnown(cpuType uint32) bool {
	switch cpuType {
	case 6, 7, 7 | CPUArch64, 8, 8 | CPUArch64, 11, 12, 12 | CPUArch64,
		14, 14 | CPUArch64, 15, 15 | CPUArch64, 18, 18 | CPUArch64:
		return true
	default:
		return false
	}
}

func CPUBits(cpuType uint32) int {
	if cpuType&CPUArch64 != 0 {
		return 64
	}
	return 32
}
