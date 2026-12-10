package dwarfline

const (
	lnsCopy             byte = 1
	lnsAdvancePC        byte = 2
	lnsAdvanceLine      byte = 3
	lnsSetFile          byte = 4
	lnsSetColumn        byte = 5
	lnsNegateStmt       byte = 6
	lnsSetBasicBlock    byte = 7
	lnsConstAddPC       byte = 8
	lnsFixedAdvancePC   byte = 9
	lnsSetPrologueEnd   byte = 10
	lnsSetEpilogueBegin byte = 11
	lnsSetISA           byte = 12
	lneEndSequence      byte = 1
	lneSetAddress       byte = 2
	lneDefineFile       byte = 3
	lneSetDiscriminator byte = 4
)

func runProgram(c *cursor, unit *Unit, state *lineState, opts Options, rows *recordBuffer) *ParseError {
	sequence := 0
	for !c.AtLimit() {
		record, emitted, parseErr := stepOpcode(c, unit, state, opts, sequence)
		if parseErr != nil {
			return parseErr
		}
		if !emitted {
			continue
		}
		unit.RecordCount++
		rows.add(record)
		if record.EndSequence {
			sequence++
			state.reset(unit)
		} else {
			state.clearTransientRowFlags()
		}
	}
	return nil
}

func stepOpcode(c *cursor, unit *Unit, state *lineState, opts Options, sequence int) (Record, bool, *ParseError) {
	c.SetLimit(unit.EndOffset)
	opOffset := c.Offset()
	opcode, err := c.readByte()
	if err != nil {
		return Record{}, false, truncationError(unit.Index, opOffset, "line program opcode")
	}

	if opcode >= unit.OpcodeBase {
		adjusted := int(opcode - unit.OpcodeBase)
		lineRange := int(unit.LineRange)
		state.advancePC(unit, uint64(adjusted/lineRange))
		state.Line += int64(unit.LineBase) + int64(adjusted%lineRange)
		return state.snapshot(unit, sequence, opOffset, false), true, nil
	}

	switch opcode {
	case 0:
		return stepExtendedOpcode(c, unit, state, opts, sequence, opOffset)
	case lnsCopy:
		return state.snapshot(unit, sequence, opOffset, false), true, nil
	case lnsAdvancePC:
		advance, operandOffset, parseErr := readULEB(c, unit.Index, "DW_LNS_advance_pc operand")
		if parseErr != nil {
			return Record{}, false, parseErr
		}
		_ = operandOffset
		state.advancePC(unit, advance)
		return Record{}, false, nil
	case lnsAdvanceLine:
		delta, _, parseErr := readSLEB(c, unit.Index, "DW_LNS_advance_line operand")
		if parseErr != nil {
			return Record{}, false, parseErr
		}
		state.Line += delta
		return Record{}, false, nil
	case lnsSetFile:
		fileIndex, operandOffset, parseErr := readULEB(c, unit.Index, "DW_LNS_set_file operand")
		if parseErr != nil {
			return Record{}, false, parseErr
		}
		state.FileIndex = int(fileIndex)
		if !opts.AllowUnresolvedReferences && !fileIndexExists(unit, state.FileIndex) {
			return Record{}, false, newParseError(unit.Index, operandOffset, ErrInvalidFileIndex,
				"DW_LNS_set_file references file %d but table has %d entries", fileIndex, len(unit.Files))
		}
		return Record{}, false, nil
	case lnsSetColumn:
		column, _, parseErr := readULEB(c, unit.Index, "DW_LNS_set_column operand")
		if parseErr != nil {
			return Record{}, false, parseErr
		}
		state.Column = int64(column)
		return Record{}, false, nil
	case lnsNegateStmt:
		state.IsStatement = !state.IsStatement
		return Record{}, false, nil
	case lnsSetBasicBlock:
		state.BasicBlock = true
		return Record{}, false, nil
	case lnsConstAddPC:
		adjusted := int(255 - unit.OpcodeBase)
		state.advancePC(unit, uint64(adjusted/int(unit.LineRange)))
		return Record{}, false, nil
	case lnsFixedAdvancePC:
		operandOffset := c.Offset()
		value, readErr := c.readUint(2, opts.ByteOrder)
		if readErr != nil {
			return Record{}, false, truncationError(unit.Index, operandOffset, "DW_LNS_fixed_advance_pc operand")
		}
		state.Address += value
		return Record{}, false, nil
	case lnsSetPrologueEnd:
		state.PrologueEnd = true
		return Record{}, false, nil
	case lnsSetEpilogueBegin:
		state.EpilogueBegin = true
		return Record{}, false, nil
	case lnsSetISA:
		isa, _, parseErr := readULEB(c, unit.Index, "DW_LNS_set_isa operand")
		if parseErr != nil {
			return Record{}, false, parseErr
		}
		state.ISA = int(isa)
		return Record{}, false, nil
	default:
		argumentCount := 0
		if int(opcode) < len(unit.StandardOpcodeLengths) {
			argumentCount = unit.StandardOpcodeLengths[opcode]
		}
		for i := 0; i < argumentCount; i++ {
			if _, _, parseErr := readULEB(c, unit.Index, "unknown standard opcode argument"); parseErr != nil {
				return Record{}, false, parseErr
			}
		}
		return Record{}, false, nil
	}
}

func stepExtendedOpcode(c *cursor, unit *Unit, state *lineState, opts Options, sequence int, opOffset int64) (Record, bool, *ParseError) {
	lengthOffset := c.Offset()
	length, _, parseErr := readULEB(c, unit.Index, "extended opcode length")
	if parseErr != nil {
		return Record{}, false, parseErr
	}
	if length < 1 || length > uint64(unit.EndOffset-lengthOffset) {
		return Record{}, false, newParseError(unit.Index, lengthOffset, ErrInvalidExtendedOpcode,
			"extended opcode length %d is outside unit", length)
	}
	payloadStart := c.Offset()
	payloadEnd := payloadStart + int64(length)
	if payloadEnd > unit.EndOffset {
		return Record{}, false, newParseError(unit.Index, lengthOffset, ErrInvalidExtendedOpcode,
			"extended opcode payload ends at %d but unit ends at %d", payloadEnd, unit.EndOffset)
	}

	extendedOpcodeOffset := c.Offset()
	extendedOpcode, err := c.readByte()
	if err != nil {
		return Record{}, false, truncationError(unit.Index, extendedOpcodeOffset, "extended opcode")
	}

	var record Record
	emitted := false

	switch extendedOpcode {
	case lneEndSequence:
		record = state.snapshot(unit, sequence, opOffset, true)
		emitted = true
	case lneSetAddress:
		operandStart := c.Offset()
		addressSize := payloadEnd - c.Offset()
		if addressSize != 1 && addressSize != 2 && addressSize != 4 && addressSize != 8 {
			return Record{}, false, newParseError(unit.Index, operandStart, ErrInvalidAddressSize,
				"DW_LNE_set_address has %d address bytes", addressSize)
		}
		value, readErr := c.readUint(int(addressSize), opts.ByteOrder)
		if readErr != nil {
			return Record{}, false, truncationError(unit.Index, operandStart, "DW_LNE_set_address address")
		}
		state.Address = value
	case lneDefineFile:
		c.SetLimit(payloadEnd)
		file, done, fileErr := readLegacyFileEntry(c, unit, opts, true)
		c.SetLimit(unit.EndOffset)
		if fileErr != nil {
			return Record{}, false, fileErr
		}
		if done || file == nil {
			return Record{}, false, newParseError(unit.Index, extendedOpcodeOffset, ErrInvalidExtendedOpcode,
				"DW_LNE_define_file requires a non-empty file name")
		}
		file.Index = len(unit.Files)
		unit.Files = append(unit.Files, file)
		state.FileIndex = file.Index
	case lneSetDiscriminator:
		discriminator, operandOffset, parseErr := readULEB(c, unit.Index, "DW_LNE_set_discriminator operand")
		if parseErr != nil {
			return Record{}, false, parseErr
		}
		state.Discriminator = discriminator
		_ = operandOffset
	default:
		// Unknown extended opcodes are bounded by their declared length.
	}

	if err := c.skipTo(payloadEnd); err != nil {
		return Record{}, false, truncationError(unit.Index, c.Offset(), "extended opcode payload")
	}
	c.SetLimit(unit.EndOffset)
	return record, emitted, nil
}
