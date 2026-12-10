package dwarfline

// lineState is the mutable DWARF line-number state machine registers. A fresh
// value is created for every compilation unit and reset after each end
// sequence, so no register or file-table mutation crosses a unit boundary.
type lineState struct {
	Address        uint64
	OperationIndex int
	Line           int64
	Column         int64
	FileIndex      int
	IsStatement    bool
	BasicBlock     bool
	PrologueEnd    bool
	EpilogueBegin  bool
	ISA            int
	Discriminator  uint64
}

func newLineState(unit *Unit) *lineState {
	return &lineState{
		Line:        1,
		FileIndex:   1,
		IsStatement: unit.DefaultIsStmt,
	}
}

func fileIndexExists(unit *Unit, index int) bool {
	return index >= 0 && index < len(unit.Files) && unit.Files[index] != nil
}

func (s *lineState) snapshot(unit *Unit, sequence int, offset int64, endSequence bool) Record {
	record := Record{
		Unit:           unit.Index,
		Sequence:       sequence,
		Offset:         offset,
		Address:        s.Address,
		OperationIndex: s.OperationIndex,
		Line:           s.Line,
		Column:         s.Column,
		FileIndex:      s.FileIndex,
		IsStatement:    s.IsStatement,
		BasicBlock:     s.BasicBlock,
		PrologueEnd:    s.PrologueEnd,
		EpilogueBegin:  s.EpilogueBegin,
		ISA:            s.ISA,
		Discriminator:  s.Discriminator,
		EndSequence:    endSequence,
	}
	return record
}

func (s *lineState) reset(unit *Unit) {
	*s = lineState{
		Line:        1,
		FileIndex:   1,
		IsStatement: unit.DefaultIsStmt,
	}
}

func (s *lineState) advancePC(unit *Unit, operationAdvance uint64) {
	opIndex := s.OperationIndex + int(operationAdvance)
	maxOps := int(unit.MaximumOperationsPerInstruction)
	if maxOps <= 0 {
		maxOps = 1
	}
	s.Address += uint64(unit.MinimumInstructionLength) * uint64(opIndex/maxOps)
	s.OperationIndex = opIndex % maxOps
}

func (s *lineState) clearTransientRowFlags() {
	s.BasicBlock = false
	s.PrologueEnd = false
	s.EpilogueBegin = false
	s.Discriminator = 0
}
