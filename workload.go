package dwarfline

import (
	"encoding/binary"
	"fmt"
	"strings"
)

// GenerateLineWorkload builds one or more valid little-endian DWARF 4 line
// units with a deterministic dense stream of address rows. It is used by the
// benchmark command and local verification scripts. The generated rows advance
// one address and one source line per special opcode.
func GenerateLineWorkload(unitCount, recordsPerUnit int) []byte {
	if unitCount <= 0 {
		unitCount = 1
	}
	if recordsPerUnit < 0 {
		recordsPerUnit = 0
	}

	var output strings.Builder
	for unit := 0; unit < unitCount; unit++ {
		var header []byte
		header = append(header, 1)    // minimum instruction length
		header = append(header, 1)    // maximum operations per instruction
		header = append(header, 1)    // default is_stmt
		header = append(header, 0xfb) // DWARF line_base = -5 as signed int8
		header = append(header, 14)   // line range
		header = append(header, 13)   // opcode base
		header = append(header, 0, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 1)
		header = appendCString(header, "src")
		header = appendCString(header, "")
		fileName := fmt.Sprintf("unit-%d.c", unit+1)
		header = appendCString(header, fileName)
		header = appendULEB(header, 1) // directory index
		header = appendULEB(header, 0) // mtime
		header = appendULEB(header, 0) // size
		header = appendCString(header, "")

		var program []byte
		address := uint64(0x1000 + unit*0x100000)
		program = appendExtendedSetAddress(program, address)
		for record := 0; record < recordsPerUnit; record++ {
			// Exercise several standard opcodes around every emitted row.
			// The column value uses a two-byte ULEB128 encoding.
			program = append(program, 5) // DW_LNS_set_column
			program = appendULEB(program, uint64(128+(record%1000)))
			program = append(program, 12) // DW_LNS_set_isa
			program = appendULEB(program, uint64(record%16))
			program = append(program, 7)  // DW_LNS_set_basic_block
			program = append(program, 10) // DW_LNS_set_prologue_end
			program = append(program, 33) // special: address +1, line +1
		}
		program = append(program, 2) // DW_LNS_advance_pc
		program = appendULEB(program, 2)
		program = appendEndSequence(program)

		unitLength := 2 + 4 + len(header) + len(program)
		var lengthBytes [4]byte
		binary.LittleEndian.PutUint32(lengthBytes[:], uint32(unitLength))
		output.Write(lengthBytes[:])
		output.WriteByte(4)
		output.WriteByte(0)
		var headerLengthBytes [4]byte
		binary.LittleEndian.PutUint32(headerLengthBytes[:], uint32(len(header)))
		output.Write(headerLengthBytes[:])
		output.Write(header)
		output.Write(program)
	}
	return []byte(output.String())
}

func appendCString(buffer []byte, value string) []byte {
	buffer = append(buffer, value...)
	return append(buffer, 0)
}

func appendULEB(buffer []byte, value uint64) []byte {
	var encoded [10]byte
	n := binary.PutUvarint(encoded[:], value)
	return append(buffer, encoded[:n]...)
}

func appendExtendedSetAddress(buffer []byte, address uint64) []byte {
	payload := make([]byte, 8)
	binary.LittleEndian.PutUint64(payload, address)
	buffer = append(buffer, 0) // extended opcode marker
	buffer = appendULEB(buffer, uint64(1+len(payload)))
	buffer = append(buffer, 2) // DW_LNE_set_address
	return append(buffer, payload...)
}

func appendEndSequence(buffer []byte) []byte {
	buffer = append(buffer, 0)
	buffer = appendULEB(buffer, 1)
	buffer = append(buffer, 1) // DW_LNE_end_sequence
	return buffer
}
