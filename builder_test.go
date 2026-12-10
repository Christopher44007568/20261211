package dwarfline_test

import (
	"encoding/binary"
	"io"
)

type lineBuilder struct {
	data []byte
}

func newLineBuilder() *lineBuilder { return &lineBuilder{} }

func (b *lineBuilder) bytes(value []byte) *lineBuilder {
	b.data = append(b.data, value...)
	return b
}

func (b *lineBuilder) u8(value byte) *lineBuilder {
	b.data = append(b.data, value)
	return b
}

func (b *lineBuilder) u16(value uint16) *lineBuilder {
	var encoded [2]byte
	binary.LittleEndian.PutUint16(encoded[:], value)
	return b.bytes(encoded[:])
}

func (b *lineBuilder) u32(value uint32) *lineBuilder {
	var encoded [4]byte
	binary.LittleEndian.PutUint32(encoded[:], value)
	return b.bytes(encoded[:])
}

func (b *lineBuilder) u64(value uint64) *lineBuilder {
	var encoded [8]byte
	binary.LittleEndian.PutUint64(encoded[:], value)
	return b.bytes(encoded[:])
}

func (b *lineBuilder) s8(value int8) *lineBuilder {
	return b.u8(byte(value))
}

func (b *lineBuilder) uleb(value uint64) *lineBuilder {
	var encoded [10]byte
	n := binary.PutUvarint(encoded[:], value)
	return b.bytes(encoded[:n])
}

func (b *lineBuilder) sleb(value int64) *lineBuilder {
	var encoded [10]byte
	n := binary.PutVarint(encoded[:], value)
	return b.bytes(encoded[:n])
}

func (b *lineBuilder) cstring(value string) *lineBuilder {
	b.data = append(b.data, value...)
	b.data = append(b.data, 0)
	return b
}

func (b *lineBuilder) len() int { return len(b.data) }

func (b *lineBuilder) build() []byte { return append([]byte(nil), b.data...) }

// extended emits an extended opcode whose declared length includes the
// extended opcode byte but not the ULEB length field.
func (b *lineBuilder) extended(opcode byte, payload []byte) *lineBuilder {
	b.u8(0)
	b.uleb(uint64(1 + len(payload)))
	b.u8(opcode)
	b.bytes(payload)
	return b
}

func (b *lineBuilder) setAddress(address uint64) *lineBuilder {
	payload := newLineBuilder().u64(address).build()
	return b.extended(2, payload)
}

func (b *lineBuilder) endSequence() *lineBuilder {
	return b.extended(1, nil)
}

func standardOpcodeLengths() []byte {
	return []byte{0, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 1}
}

func finishLegacyUnit(headerBody, program []byte) []byte {
	unit := newLineBuilder()
	unit.u32(0) // Patched with the unit length below.
	unit.u16(4)
	unit.u32(uint32(len(headerBody)))
	unit.bytes(headerBody)
	unit.bytes(program)
	data := unit.build()
	binary.LittleEndian.PutUint32(data[0:4], uint32(len(data)-4))
	return data
}

func richLegacyStream() []byte {
	header := newLineBuilder()
	header.u8(1).u8(1).u8(1).s8(-5).u8(14).u8(13)
	header.bytes(standardOpcodeLengths())
	header.cstring("src")
	header.cstring("/include")
	header.cstring("")
	header.cstring("main.c").uleb(1).uleb(0).uleb(0)
	header.cstring("util.h").uleb(2).uleb(0).uleb(0)
	header.cstring("")

	program := newLineBuilder()
	program.u8(5).uleb(19) // DW_LNS_set_column 19
	program.setAddress(0x1000)
	program.u8(33) // special: address +1, line +1
	program.u8(5).uleb(14)
	program.u8(173)                                       // special: address +11, line +1
	program.u8(4).uleb(2)                                 // DW_LNS_set_file util.h
	program.u8(10)                                        // DW_LNS_set_prologue_end
	program.u8(34)                                        // special: address +1, line +2
	program.u8(1)                                         // DW_LNS_copy
	program.u8(8)                                         // DW_LNS_const_add_pc
	program.u8(76)                                        // special: address +4, line +2
	program.extended(4, newLineBuilder().uleb(2).build()) // discriminator
	program.u8(19)                                        // special: address +0, line +1
	program.u8(9).u16(0x0100)                             // DW_LNS_fixed_advance_pc
	program.endSequence()

	// A second sequence in the same unit must reset state.
	program.setAddress(0x2000)
	program.u8(33)
	program.endSequence()

	first := finishLegacyUnit(header.build(), program.build())

	secondHeader := newLineBuilder()
	secondHeader.u8(1).u8(1).u8(0).s8(-5).u8(14).u8(13)
	secondHeader.bytes(standardOpcodeLengths())
	secondHeader.cstring("other-src")
	secondHeader.cstring("")
	secondHeader.cstring("other.c").uleb(1).uleb(7).uleb(99)
	secondHeader.cstring("")

	secondProgram := newLineBuilder()
	secondProgram.setAddress(0x3000)
	secondProgram.u8(33)
	secondProgram.endSequence()
	second := finishLegacyUnit(secondHeader.build(), secondProgram.build())

	return append(first, second...)
}

type chunkReader struct {
	data   []byte
	size   int
	offset int
}

func (r *chunkReader) Read(p []byte) (int, error) {
	if r.offset >= len(r.data) {
		return 0, io.EOF
	}
	size := r.size
	if size <= 0 || size > len(p) {
		size = len(p)
	}
	remaining := len(r.data) - r.offset
	if size > remaining {
		size = remaining
	}
	n := copy(p, r.data[r.offset:r.offset+size])
	r.offset += n
	return n, nil
}

type randomChunkReader struct {
	data   []byte
	offset int
	seed   uint64
}

func (r *randomChunkReader) Read(p []byte) (int, error) {
	if r.offset >= len(r.data) {
		return 0, io.EOF
	}
	r.seed = r.seed*6364136223846793005 + 1442695040888963407
	size := int(r.seed>>32)%73 + 1
	if size > len(p) {
		size = len(p)
	}
	remaining := len(r.data) - r.offset
	if size > remaining {
		size = remaining
	}
	n := copy(p, r.data[r.offset:r.offset+size])
	r.offset += n
	return n, nil
}
