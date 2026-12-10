package dwarfline_test

import (
	"reflect"
	"testing"

	dwarfline "dwarfline"
)

func TestRichStreamRecordsAndIsolation(t *testing.T) {
	stream := richLegacyStream()
	report := dwarfline.ParseBytes(stream)
	if report.Error != nil {
		t.Fatalf("ParseBytes returned first error %+v", report.Error)
	}
	if len(report.Units) != 2 {
		t.Fatalf("units = %d, want 2", len(report.Units))
	}
	if len(report.Records) != 11 {
		t.Fatalf("records = %d, want 11: %#v", len(report.Records), report.Records)
	}
	if report.Units[0].RecordCount != 9 || report.Units[1].RecordCount != 2 {
		t.Fatalf("unit record counts = %d,%d, want 9,2", report.Units[0].RecordCount, report.Units[1].RecordCount)
	}

	want := []struct {
		unit      int
		sequence  int
		kind      string
		address   uint64
		line      int64
		column    int64
		fileIndex int
		file      string
		end       bool
		prologue  bool
		disc      uint64
	}{
		{0, 0, "row", 0x1001, 2, 19, 1, "main.c", false, false, 0},
		{0, 0, "row", 0x100c, 3, 14, 1, "main.c", false, false, 0},
		{0, 0, "row", 0x100d, 5, 14, 2, "util.h", false, true, 0},
		{0, 0, "row", 0x100d, 5, 14, 2, "util.h", false, false, 0},
		{0, 0, "row", 0x1022, 7, 14, 2, "util.h", false, false, 0},
		{0, 0, "row", 0x1022, 8, 14, 2, "util.h", false, false, 2},
		{0, 0, "end_sequence", 0x1122, 8, 14, 2, "util.h", true, false, 0},
		{0, 1, "row", 0x2001, 2, 0, 1, "main.c", false, false, 0},
		{0, 1, "end_sequence", 0x2001, 2, 0, 1, "main.c", true, false, 0},
		{1, 0, "row", 0x3001, 2, 0, 1, "other.c", false, false, 0},
		{1, 0, "end_sequence", 0x3001, 2, 0, 1, "other.c", true, false, 0},
	}

	for i, wanted := range want {
		got := report.Records[i]
		if got.Unit != wanted.unit || got.Sequence != wanted.sequence || got.Kind() != wanted.kind ||
			got.Address != wanted.address || got.Line != wanted.line || got.Column != wanted.column ||
			got.FileIndex != wanted.fileIndex || report.SourceName(got) != wanted.file || got.EndSequence != wanted.end ||
			got.PrologueEnd != wanted.prologue || got.Discriminator != wanted.disc {
			t.Errorf("record %d = %+v source=%q, want %+v", i, got, report.SourceName(got), wanted)
		}
		if got.Offset < 0 || int(got.Offset) >= len(stream) {
			t.Errorf("record %d offset %d outside stream length %d", i, got.Offset, len(stream))
		}
	}

	if report.Units[0].Directories[1].Name != "src" || report.Units[0].Files[2].Path != "/include/util.h" {
		t.Fatalf("unexpected first unit tables: %+v %+v", report.Units[0].Directories, report.Units[0].Files)
	}
	if report.Units[1].Files[1].Name != "other.c" || report.Units[1].Files[1].Path != "other-src/other.c" {
		t.Fatalf("second unit table leaked or resolved incorrectly: %+v", report.Units[1].Files)
	}
}

func TestChunkedReadersMatchWholeFile(t *testing.T) {
	stream := richLegacyStream()
	whole := dwarfline.ParseBytes(stream).Signature()

	sizes := []int{1, 2, 3, 5, 7, 11, 16, 32, 64, 128, 257, 4096}
	for _, size := range sizes {
		report, err := dwarfline.ParseReader(&chunkReader{data: stream, size: size})
		if err != nil {
			t.Fatalf("chunk size %d returned error %v", size, err)
		}
		if got := report.Signature(); !reflect.DeepEqual(got, whole) {
			t.Fatalf("chunk size %d signature differs:\nwhole=%+v\ngot=%+v", size, whole, got)
		}
	}

	randomReport, err := dwarfline.ParseReader(&randomChunkReader{data: stream, seed: 20261211})
	if err != nil {
		t.Fatalf("random chunks returned error %v", err)
	}
	if got := randomReport.Signature(); !reflect.DeepEqual(got, whole) {
		t.Fatalf("random chunk signature differs:\nwhole=%+v\ngot=%+v", whole, got)
	}
}

func TestTruncatedPrefixesAreChunkIndependent(t *testing.T) {
	stream := richLegacyStream()
	chunkSizes := []int{1, 2, 3, 7, 64}

	for prefixLength := 0; prefixLength <= len(stream); prefixLength++ {
		prefix := stream[:prefixLength]
		whole := dwarfline.ParseBytes(prefix).Signature()
		for _, size := range chunkSizes {
			chunked, err := dwarfline.ParseReader(&chunkReader{data: prefix, size: size})
			if err != nil && chunked.Error == nil {
				t.Fatalf("prefix %d chunk %d: ParseReader returned err %v without report error", prefixLength, size, err)
			}
			if got := chunked.Signature(); !reflect.DeepEqual(got, whole) {
				t.Fatalf("prefix %d chunk %d signature differs:\nwhole=%+v\ngot=%+v", prefixLength, size, whole, got)
			}
		}
	}
}

func TestEmptyAndPartialUnitLength(t *testing.T) {
	empty := dwarfline.ParseBytes(nil)
	if empty.Error != nil || len(empty.Records) != 0 || len(empty.Units) != 0 {
		t.Fatalf("empty input report = %+v", empty)
	}

	partial := []byte{0x68}
	whole := dwarfline.ParseBytes(partial)
	if whole.Error == nil || whole.Error.Code != dwarfline.ErrTruncated || whole.Error.Offset != 0 {
		t.Fatalf("partial length error = %+v", whole.Error)
	}
	chunked, err := dwarfline.ParseReader(&chunkReader{data: partial, size: 1})
	if err == nil || chunked.Error == nil {
		t.Fatalf("chunked partial length report err=%v report=%+v", err, chunked)
	}
	if !reflect.DeepEqual(chunked.Signature(), whole.Signature()) {
		t.Fatalf("partial length signatures differ: %+v vs %+v", chunked.Signature(), whole.Signature())
	}
}

func TestFirstErrorOffsetsForMalformedHeaders(t *testing.T) {
	stream := richLegacyStream()
	badVersion := append([]byte(nil), stream...)
	badVersion[4] = 6
	badVersion[5] = 0
	report := dwarfline.ParseBytes(badVersion)
	if report.Error == nil || report.Error.Code != dwarfline.ErrUnsupportedVersion || report.Error.Offset != 4 || report.Error.Unit != 0 {
		t.Fatalf("bad version error = %+v", report.Error)
	}

	header := newLineBuilder()
	header.u8(1).u8(1).u8(1).s8(-5).u8(0).u8(13) // line_range=0 at header offset 4 relative body
	header.bytes(standardOpcodeLengths())
	header.cstring("").cstring("")
	unit := finishLegacyUnit(header.build(), []byte{1})
	report = dwarfline.ParseBytes(unit)
	if report.Error == nil || report.Error.Code != dwarfline.ErrInvalidHeaderValue || report.Error.Offset != 14 {
		t.Fatalf("line range error = %+v, unit=%x", report.Error, unit)
	}
}

func TestInvalidFileReferencePointsAtOperand(t *testing.T) {
	header := newLineBuilder()
	header.u8(1).u8(1).u8(1).s8(-5).u8(14).u8(13)
	header.bytes(standardOpcodeLengths())
	header.cstring("src")
	header.cstring("")
	header.cstring("main.c").uleb(1).uleb(0).uleb(0)
	header.cstring("")

	program := newLineBuilder()
	program.setAddress(0x1000)
	fileOpcodeOffset := program.len()
	program.u8(4).uleb(9) // set file index 9; table has indices 0 and 1
	program.u8(33)
	unit := finishLegacyUnit(header.build(), program.build())

	// Unit layout is length(4), version(2), header_length(4), then the header
	// body. The program begins after the declared header length.
	headerLength := binaryLittleEndianUint32(unit[6:10])
	programStart := int64(10 + headerLength)
	wantOffset := programStart + int64(fileOpcodeOffset+1)

	report := dwarfline.ParseBytes(unit)
	if report.Error == nil || report.Error.Code != dwarfline.ErrInvalidFileIndex || report.Error.Offset != wantOffset {
		t.Fatalf("file reference error = %+v, want offset %d", report.Error, wantOffset)
	}
	if len(report.Records) != 0 {
		t.Fatalf("expected no emitted records before invalid file, got %d", len(report.Records))
	}
}

func binaryLittleEndianUint32(data []byte) uint32 {
	return uint32(data[0]) | uint32(data[1])<<8 | uint32(data[2])<<16 | uint32(data[3])<<24
}

func TestDWARF5InlineTablesAndExplicitFileIndex(t *testing.T) {
	header := newLineBuilder()
	header.u8(1)  // minimum instruction length
	header.u8(1)  // maximum operations per instruction
	header.u8(1)  // default is_stmt
	header.s8(-5) // line base
	header.u8(14) // line range
	header.u8(13) // opcode base
	header.bytes(standardOpcodeLengths())

	header.u8(1)         // directory entry format count
	header.uleb(1).u8(8) // DW_LNCT_path, DW_FORM_string
	header.uleb(1)       // directory count
	header.cstring("src")

	header.u8(2)            // file entry format count
	header.uleb(1).u8(8)    // path, string
	header.uleb(2).u8(0x0f) // directory index, UDATA
	header.uleb(1)          // file count
	header.cstring("main.c").uleb(0)

	program := newLineBuilder()
	program.setAddress(0x5000)
	program.u8(4).uleb(0) // DW_LNS_set_file entry zero
	program.u8(33)
	program.endSequence()

	unit := finishDWARF5Unit(header.build(), program.build())
	report := dwarfline.ParseBytes(unit)
	if report.Error != nil {
		t.Fatalf("DWARF5 parse error %+v", report.Error)
	}
	if len(report.Units[0].Directories) != 1 || report.Units[0].Directories[0].Name != "src" {
		t.Fatalf("directories = %+v", report.Units[0].Directories)
	}
	if len(report.Units[0].Files) != 1 || report.Units[0].Files[0].Index != 0 || report.Units[0].Files[0].Path != "src/main.c" {
		t.Fatalf("files = %+v", report.Units[0].Files)
	}
	if len(report.Records) != 2 {
		t.Fatalf("records = %d", len(report.Records))
	}
	row := report.Records[0]
	if row.FileIndex != 0 || report.SourceName(row) != "main.c" || report.SourcePath(row) != "src/main.c" || row.Address != 0x5001 || row.Line != 2 {
		t.Fatalf("DWARF5 row = %+v source=%q path=%q", row, report.SourceName(row), report.SourcePath(row))
	}
}

func finishDWARF5Unit(headerBody, program []byte) []byte {
	unit := newLineBuilder()
	unit.u32(0)
	unit.u16(5)
	unit.u8(8) // address size
	unit.u8(0) // segment selector size
	unit.u32(uint32(len(headerBody)))
	unit.bytes(headerBody)
	unit.bytes(program)
	data := unit.build()
	binaryLittleEndianPutUint32(data[0:4], uint32(len(data)-4))
	return data
}

func binaryLittleEndianPutUint32(data []byte, value uint32) {
	data[0] = byte(value)
	data[1] = byte(value >> 8)
	data[2] = byte(value >> 16)
	data[3] = byte(value >> 24)
}
