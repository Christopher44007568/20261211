package dwarfline

const recordBlockSize = 16_384

// recordBuffer collects compact rows in fixed-size blocks. The parser writes
// one row per state-machine emission without growing a single slice through
// many copy steps. parseCursor flattens the blocks once into Report.Records.
type recordBuffer struct {
	blocks  [][]Record
	current []Record
}

func (b *recordBuffer) add(record Record) {
	if len(b.current) == cap(b.current) {
		b.current = make([]Record, 0, recordBlockSize)
		b.blocks = append(b.blocks, b.current)
	}
	b.current = append(b.current, record)
	if len(b.blocks) > 0 {
		b.blocks[len(b.blocks)-1] = b.current
	}
}

func (b *recordBuffer) flatten() []Record {
	total := 0
	for _, block := range b.blocks {
		total += len(block)
	}
	records := make([]Record, 0, total)
	for _, block := range b.blocks {
		records = append(records, block...)
	}
	return records
}
