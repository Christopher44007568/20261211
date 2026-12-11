package machoslice

import (
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"unsafe"
)

const (
	machHeaderSize32 = 28
	machHeaderSize64 = 32
	fatHeaderSize    = 8
	fatArchSize32    = 20
	fatArchSize64    = 32
)

type phase int

const (
	phaseMagic phase = iota
	phaseThinHeader
	phaseFatCount
	phaseFatArch
	phaseDone
)

// StreamParser parses a Mach-O container from arbitrary sequential chunks.
// It never accumulates the complete input. The only reassembly storage is a
// fixed 32-byte scratch array for the current header or table record.
type StreamParser struct {
	total int64
	phase phase

	scratch [32]byte
	have    int
	target  int

	magic     [4]byte
	order     ByteOrder
	container ContainerKind
	thinBits  int
	fat64     bool
	entrySize int
	count     uint32
	nextIndex uint32

	architectures []Architecture
	slices        []Slice
	overlaps      []Overlap
	errors        []ParseError
	firstError    *ParseError
	report        *Report
}

// NewStreamParser creates an empty deterministic chunk parser.
func NewStreamParser() *StreamParser {
	return &StreamParser{
		phase:  phaseMagic,
		target: 4,
	}
}

// Parse parses a complete in-memory file using the same state machine as
// Feed. It is the canonical whole-file reference for chunk-equivalence tests.
func Parse(data []byte) *Report {
	parser := NewStreamParser()
	parser.Feed(data)
	return parser.Finish()
}

// ParseReader streams r in fixed-size chunks. A non-positive chunk size uses
// 64 KiB. The returned report is always non-nil; parse failures are in
// Report.FirstError and Report.Errors.
func ParseReader(r io.Reader, chunkSize int) (*Report, error) {
	if chunkSize <= 0 {
		chunkSize = 64 * 1024
	}
	buffer := make([]byte, chunkSize)
	parser := NewStreamParser()
	for {
		n, readErr := r.Read(buffer)
		if n > 0 {
			parser.Feed(buffer[:n])
		}
		if readErr == io.EOF {
			break
		}
		if readErr != nil {
			return parser.Finish(), readErr
		}
	}
	return parser.Finish(), nil
}

// Feed consumes one arbitrary shard. Chunk boundaries have no effect on the
// final report or absolute error offsets.
func (p *StreamParser) Feed(chunk []byte) {
	p.total += int64(len(chunk))
	if p.phase == phaseDone || len(chunk) == 0 {
		return
	}

	pos := 0
	for pos < len(chunk) && p.phase != phaseDone {
		needed := p.target - p.have
		if needed <= 0 {
			p.have = 0
			needed = p.target
		}
		take := min(needed, len(chunk)-pos)
		copied := copy(p.scratch[p.have:p.target], chunk[pos:pos+take])
		p.have += copied
		pos += take

		if p.have < p.target {
			return
		}

		p.completeRecord()
		p.have = 0
	}
}

// Finish finalizes truncation checks, validates declared boundaries, computes
// overlap relationships, and returns the canonical report. It is idempotent.
func (p *StreamParser) Finish() *Report {
	if p.report != nil {
		return p.report
	}

	if p.container == ContainerThin32 || p.container == ContainerThin64 {
		if len(p.slices) == 1 {
			p.slices[0].Size = uint64(p.total)
		}
	}

	p.validateSlices()
	p.addStructuralTruncationError()
	p.computeOverlaps()

	order := make([]string, 0, len(p.architectures))
	for _, architecture := range p.architectures {
		order = append(order, architecture.Name)
	}

	errors := p.errors
	if errors == nil {
		errors = []ParseError{}
	}
	slices := p.slices
	if slices == nil {
		slices = []Slice{}
	}
	for i := range slices {
		if slices[i].Overlaps == nil {
			slices[i].Overlaps = []int{}
		}
	}
	overlaps := p.overlaps
	if overlaps == nil {
		overlaps = []Overlap{}
	}
	architectures := p.architectures
	if architectures == nil {
		architectures = []Architecture{}
	}

	p.report = &Report{
		ContractVersion:   ContractVersion,
		Container:         p.container,
		ByteOrder:         p.order,
		InputSize:         p.total,
		Truncated:         p.isStructurallyTruncated(),
		ArchitectureOrder: order,
		Architectures:     architectures,
		Slices:            slices,
		Overlaps:          overlaps,
		FirstError:        p.firstError,
		Errors:            errors,
	}
	return p.report
}

// ScratchBytes reports the fixed reassembly storage owned by the parser.
// Report metadata is separate and scales with the number of table records.
func (p *StreamParser) ScratchBytes() int {
	return int(unsafe.Sizeof(p.scratch))
}

// StateBytes is a conservative estimate of parser-owned Go storage. It does
// not include caller-owned input chunks or the short-lived benchmark buffer.
func (p *StreamParser) StateBytes() int {
	state := int(unsafe.Sizeof(*p))
	state += cap(p.architectures) * int(unsafe.Sizeof(Architecture{}))
	state += cap(p.slices) * int(unsafe.Sizeof(Slice{}))
	state += cap(p.errors) * int(unsafe.Sizeof(ParseError{}))
	state += cap(p.overlaps) * int(unsafe.Sizeof(Overlap{}))
	return state
}

func (p *StreamParser) completeRecord() {
	switch p.phase {
	case phaseMagic:
		p.handleMagic()
	case phaseThinHeader:
		p.handleThinHeader()
	case phaseFatCount:
		p.handleFatCount()
	case phaseFatArch:
		p.handleFatArch()
	}
}

func (p *StreamParser) handleMagic() {
	raw := p.scratch[:4]
	be := binary.BigEndian.Uint32(raw)
	le := binary.LittleEndian.Uint32(raw)

	switch {
	case be == MagicMachO32 || be == MagicMachO64:
		p.magic = [4]byte(raw)
		p.startThin(be)
	case le == MagicMachO32 || le == MagicMachO64:
		p.magic = [4]byte(raw)
		p.startThin(le)
	case be == MagicFat32 || be == MagicFatCIGAM32:
		p.magic = [4]byte(raw)
		if be == MagicFatCIGAM32 {
			p.startFat(ContainerFat32, ByteOrderLittleEndian)
		} else {
			p.startFat(ContainerFat32, ByteOrderBigEndian)
		}
	case be == MagicFat64 || be == MagicFatCIGAM64:
		p.magic = [4]byte(raw)
		if be == MagicFatCIGAM64 {
			p.startFat(ContainerFat64, ByteOrderLittleEndian)
		} else {
			p.startFat(ContainerFat64, ByteOrderBigEndian)
		}
	case le == MagicFat32:
		p.magic = [4]byte(raw)
		p.startFat(ContainerFat32, ByteOrderLittleEndian)
	case le == MagicFat64:
		p.magic = [4]byte(raw)
		p.startFat(ContainerFat64, ByteOrderLittleEndian)
	default:
		p.addError(ParseError{
			Code:     ErrInvalidMagic,
			Offset:   0,
			Field:    "magic",
			Message:  "unrecognized Mach-O or fat header magic",
			Expected: "0xfeedface, 0xfeedfacf, 0xcafebabe, or 0xcafebabf (with byte-swapped forms)",
			Actual:   fmt.Sprintf("big-endian=0x%08x little-endian=0x%08x", be, le),
		})
		p.container = ContainerUnknown
		p.phase = phaseDone
	}
}

func (p *StreamParser) startThin(canonicalMagic uint32) {
	if canonicalMagic == MagicMachO64 {
		p.container = ContainerThin64
		p.thinBits = 64
		p.target = machHeaderSize64 - 4
	} else {
		p.container = ContainerThin32
		p.thinBits = 32
		p.target = machHeaderSize32 - 4
	}
	if binary.BigEndian.Uint32(p.magic[:]) == canonicalMagic {
		p.order = ByteOrderBigEndian
	} else {
		p.order = ByteOrderLittleEndian
	}
	p.phase = phaseThinHeader
}

func (p *StreamParser) startFat(kind ContainerKind, order ByteOrder) {
	p.container = kind
	p.order = order
	p.fat64 = kind == ContainerFat64
	if p.fat64 {
		p.entrySize = fatArchSize64
	} else {
		p.entrySize = fatArchSize32
	}
	p.target = fatHeaderSize - 4
	p.phase = phaseFatCount
}

func (p *StreamParser) handleThinHeader() {
	var header [machHeaderSize64]byte
	copy(header[:4], p.magic[:])
	copy(header[4:], p.scratch[:p.target])

	cpuType := p.readUint32(header[4:8])
	cpuSubtype := p.readUint32(header[8:12])
	magic := p.readUint32(header[:4])

	architecture := Architecture{
		Index:            0,
		Name:             CPUName(cpuType),
		CpuType:          cpuType,
		CpuSubtype:       cpuSubtype,
		Bits:             p.thinBits,
		ByteOrder:        p.order,
		Known:            CPUKnown(cpuType),
		SliceIndex:       0,
		HeaderOffset:     0,
		MachHeaderOffset: 0,
		Magic:            magic,
	}
	p.architectures = append(p.architectures, architecture)

	slice := Slice{
		Index:             0,
		ArchitectureIndex: 0,
		Name:              architecture.Name,
		CpuType:           cpuType,
		CpuSubtype:        cpuSubtype,
		Bits:              p.thinBits,
		ByteOrder:         p.order,
		HeaderKind:        string(p.container),
		TableOffset:       0,
		Offset:            0,
		Alignment:         0,
		Status:            SliceConfirmed,
		Overlaps:          []int{},
	}
	if !architecture.Known {
		slice.Status = SliceUnknownArch
	}
	p.slices = append(p.slices, slice)
	p.phase = phaseDone
}

func (p *StreamParser) handleFatCount() {
	count := p.readUint32(p.scratch[:4])
	p.count = count
	if count == 0 {
		p.addError(ParseError{
			Code:     ErrEmptyFatTable,
			Offset:   fatHeaderSize,
			Field:    "nfat_arch",
			Message:  "fat container declares no architecture records",
			Expected: "nfat_arch >= 1",
			Actual:   "0",
		})
		p.phase = phaseDone
		return
	}
	p.nextIndex = 0
	p.target = p.entrySize
	p.phase = phaseFatArch
}

func (p *StreamParser) handleFatArch() {
	record := p.scratch[:p.entrySize]
	index := int(p.nextIndex)
	tableOffset := int64(fatHeaderSize) + int64(p.nextIndex)*int64(p.entrySize)

	cpuType := p.readUint32(record[0:4])
	cpuSubtype := p.readUint32(record[4:8])

	var offset uint64
	var size uint64
	var alignment uint32
	var reserved uint32

	if p.fat64 {
		offset = p.readUint64(record[8:16])
		size = p.readUint64(record[16:24])
		alignment = p.readUint32(record[24:28])
		reserved = p.readUint32(record[28:32])
	} else {
		offset = uint64(p.readUint32(record[8:12]))
		size = uint64(p.readUint32(record[12:16]))
		alignment = p.readUint32(record[16:20])
	}

	name := CPUName(cpuType)
	known := CPUKnown(cpuType)
	architecture := Architecture{
		Index:            index,
		Name:             name,
		CpuType:          cpuType,
		CpuSubtype:       cpuSubtype,
		Bits:             CPUBits(cpuType),
		ByteOrder:        p.order,
		Known:            known,
		SliceIndex:       index,
		HeaderOffset:     tableOffset,
		MachHeaderOffset: int64(offset),
		Magic:            0,
	}
	p.architectures = append(p.architectures, architecture)

	status := SliceConfirmed
	if !known {
		status = SliceUnknownArch
	}
	slice := Slice{
		Index:             index,
		ArchitectureIndex: index,
		Name:              name,
		CpuType:           cpuType,
		CpuSubtype:        cpuSubtype,
		Bits:              CPUBits(cpuType),
		ByteOrder:         p.order,
		HeaderKind:        string(p.container),
		TableOffset:       tableOffset,
		Offset:            offset,
		Size:              size,
		Alignment:         alignment,
		Reserved:          reserved,
		InBounds:          true,
		Status:            status,
		Overlaps:          []int{},
	}
	p.slices = append(p.slices, slice)
	p.nextIndex++
	if p.nextIndex >= p.count {
		p.phase = phaseDone
	}
}

func (p *StreamParser) validateSlices() {
	for i := range p.slices {
		slice := &p.slices[i]
		end, overflow := addUint64Checked(slice.Offset, slice.Size)
		if overflow {
			slice.End = math.MaxUint64
		} else {
			slice.End = end
		}

		if !overflow && end <= uint64(p.total) {
			slice.InBounds = true
			if slice.Status != SliceUnknownArch {
				slice.Status = SliceConfirmed
			}
			continue
		}

		slice.InBounds = false
		if slice.Status != SliceUnknownArch {
			slice.Status = SliceOutOfBounds
		}

		fieldOffset := slice.TableOffset + int64(p.sizeFieldOffset())
		field := "size"
		if slice.Offset > uint64(p.total) {
			fieldOffset = slice.TableOffset + int64(p.offsetFieldOffset())
			field = "offset"
		}
		index := i
		p.addError(ParseError{
			Code:            ErrSliceOutOfBounds,
			Offset:          fieldOffset,
			StructureOffset: slice.TableOffset,
			Field:           field,
			Message:         "slice interval extends outside the current container",
			Expected:        fmt.Sprintf("offset + size <= %d", p.total),
			Actual:          fmt.Sprintf("offset=%d size=%d end=%d overflow=%t", slice.Offset, slice.Size, slice.End, overflow),
			SliceIndex:      &index,
		})
	}
}

func (p *StreamParser) addStructuralTruncationError() {
	switch p.phase {
	case phaseMagic:
		p.addError(ParseError{
			Code:     ErrTruncatedMagic,
			Offset:   p.total,
			Field:    "magic",
			Message:  "input ended before the 4-byte container magic was complete",
			Expected: "4 bytes",
			Actual:   fmt.Sprintf("%d byte(s)", p.total),
		})
	case phaseThinHeader:
		expected := machHeaderSize32
		if p.thinBits == 64 {
			expected = machHeaderSize64
		}
		p.addError(ParseError{
			Code:            ErrTruncatedMachHeader,
			Offset:          p.total,
			StructureOffset: 0,
			Field:           "mach_header",
			Message:         "input ended before the thin Mach-O header was complete",
			Expected:        fmt.Sprintf("%d bytes", expected),
			Actual:          fmt.Sprintf("%d bytes", 4+p.have),
		})
	case phaseFatCount:
		p.addError(ParseError{
			Code:            ErrTruncatedFatHeader,
			Offset:          p.total,
			StructureOffset: 0,
			Field:           "nfat_arch",
			Message:         "input ended before the fat header count was complete",
			Expected:        "8 bytes",
			Actual:          fmt.Sprintf("%d bytes", 4+p.have),
		})
	case phaseFatArch:
		entryStart := int64(fatHeaderSize) + int64(p.nextIndex)*int64(p.entrySize)
		p.addError(ParseError{
			Code:            ErrTruncatedFatArch,
			Offset:          p.total,
			StructureOffset: entryStart,
			Field:           "fat_arch",
			Message:         "input ended before the current fat architecture record was complete",
			Expected:        fmt.Sprintf("%d bytes", p.entrySize),
			Actual:          fmt.Sprintf("%d byte(s) of record", p.have),
		})
	}
}

func (p *StreamParser) computeOverlaps() {
	for i := 0; i < len(p.slices); i++ {
		for j := i + 1; j < len(p.slices); j++ {
			a := &p.slices[i]
			b := &p.slices[j]
			start := maxUint64(a.Offset, b.Offset)
			end := minUint64(a.End, b.End)
			if start >= end {
				continue
			}

			relation := OverlapPartial
			switch {
			case a.Offset == b.Offset && a.End == b.End:
				relation = OverlapIdentical
			case a.Offset <= b.Offset && b.End <= a.End:
				relation = OverlapContainsB
			case b.Offset <= a.Offset && a.End <= b.End:
				relation = OverlapContainedBy
			}

			p.overlaps = append(p.overlaps, Overlap{
				A:        i,
				B:        j,
				Start:    start,
				End:      end,
				Bytes:    end - start,
				Relation: relation,
			})
			a.Overlaps = append(a.Overlaps, j)
			b.Overlaps = append(b.Overlaps, i)
		}
	}
}

func (p *StreamParser) addError(err ParseError) {
	p.errors = append(p.errors, err)
	if p.firstError == nil {
		errorCopy := err
		p.firstError = &errorCopy
	}
}

func (p *StreamParser) isStructurallyTruncated() bool {
	return p.phase == phaseMagic ||
		p.phase == phaseThinHeader ||
		p.phase == phaseFatCount ||
		p.phase == phaseFatArch
}

func (p *StreamParser) offsetFieldOffset() int {
	if p.fat64 {
		return 8
	}
	return 8
}

func (p *StreamParser) sizeFieldOffset() int {
	if p.fat64 {
		return 16
	}
	return 12
}

func (p *StreamParser) readUint32(b []byte) uint32 {
	if p.order == ByteOrderLittleEndian {
		return binary.LittleEndian.Uint32(b)
	}
	return binary.BigEndian.Uint32(b)
}

func (p *StreamParser) readUint64(b []byte) uint64 {
	if p.order == ByteOrderLittleEndian {
		return binary.LittleEndian.Uint64(b)
	}
	return binary.BigEndian.Uint64(b)
}

func addUint64Checked(a, b uint64) (uint64, bool) {
	if b > math.MaxUint64-a {
		return 0, true
	}
	return a + b, false
}

func maxUint64(a, b uint64) uint64 {
	if a > b {
		return a
	}
	return b
}

func minUint64(a, b uint64) uint64 {
	if a < b {
		return a
	}
	return b
}
