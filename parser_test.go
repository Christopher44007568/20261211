package machoslice_test

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"math/rand"
	"reflect"
	"testing"

	"machoslice"
)

type archSpec struct {
	cpu      uint32
	subtype  uint32
	offset   uint64
	size     uint64
	align    uint32
	reserved uint32
}

func buildThin(t *testing.T, bits int, order binary.ByteOrder, cpu, subtype uint32, tail int) []byte {
	t.Helper()
	headerSize := machHeaderSizeTest32
	magic := machoslice.MagicMachO32
	if bits == 64 {
		headerSize = machHeaderSizeTest64
		magic = machoslice.MagicMachO64
	}
	data := make([]byte, headerSize+tail)
	order.PutUint32(data[0:4], magic)
	order.PutUint32(data[4:8], cpu)
	order.PutUint32(data[8:12], subtype)
	order.PutUint32(data[12:16], 2) // MH_EXECUTE
	order.PutUint32(data[16:20], 0) // ncmds
	order.PutUint32(data[20:24], 0) // sizeofcmds
	order.PutUint32(data[24:28], 0) // flags
	if bits == 64 {
		order.PutUint32(data[28:32], 0) // reserved
	}
	return data
}

const (
	machHeaderSizeTest32 = 28
	machHeaderSizeTest64 = 32
)

func buildFat(t *testing.T, bits int, order binary.ByteOrder, entries []archSpec, totalSize int) []byte {
	t.Helper()
	entrySize := fatArchSizeTest32
	magic := machoslice.MagicFat32
	if bits == 64 {
		entrySize = fatArchSizeTest64
		magic = machoslice.MagicFat64
	}
	tableSize := fatHeaderSizeTest + len(entries)*entrySize
	if totalSize < tableSize {
		totalSize = tableSize
	}
	data := make([]byte, totalSize)
	order.PutUint32(data[0:4], magic)
	order.PutUint32(data[4:8], uint32(len(entries)))

	for i, entry := range entries {
		offset := fatHeaderSizeTest + i*entrySize
		order.PutUint32(data[offset+0:offset+4], entry.cpu)
		order.PutUint32(data[offset+4:offset+8], entry.subtype)
		if bits == 64 {
			order.PutUint64(data[offset+8:offset+16], entry.offset)
			order.PutUint64(data[offset+16:offset+24], entry.size)
			order.PutUint32(data[offset+24:offset+28], entry.align)
			order.PutUint32(data[offset+28:offset+32], entry.reserved)
		} else {
			order.PutUint32(data[offset+8:offset+12], uint32(entry.offset))
			order.PutUint32(data[offset+12:offset+16], uint32(entry.size))
			order.PutUint32(data[offset+16:offset+20], entry.align)
		}
	}
	return data
}

const (
	fatHeaderSizeTest = 8
	fatArchSizeTest32 = 20
	fatArchSizeTest64 = 32
)

func parseFixedChunks(t *testing.T, data []byte, chunkSize int) *machoslice.Report {
	t.Helper()
	parser := machoslice.NewStreamParser()
	for offset := 0; offset < len(data); offset += chunkSize {
		end := min(offset+chunkSize, len(data))
		parser.Feed(data[offset:end])
	}
	return parser.Finish()
}

func parseRandomChunks(t *testing.T, data []byte, seed int64) *machoslice.Report {
	t.Helper()
	rng := rand.New(rand.NewSource(seed))
	parser := machoslice.NewStreamParser()
	offset := 0
	for offset < len(data) {
		chunkSize := 1 + rng.Intn(257)
		if chunkSize > len(data)-offset {
			chunkSize = len(data) - offset
		}
		parser.Feed(data[offset : offset+chunkSize])
		offset += chunkSize
	}
	return parser.Finish()
}

func assertChunkEquivalence(t *testing.T, data []byte) {
	t.Helper()
	whole := machoslice.Parse(data)
	chunkSizes := []int{1, 2, 3, 4, 5, 7, 8, 13, 16, 31, 32, 63, 64, 127, 128, 255, 256, 1024, 4096, 65536}
	for _, chunkSize := range chunkSizes {
		if chunkSize > len(data) && len(data) > 0 {
			continue
		}
		got := parseFixedChunks(t, data, chunkSize)
		if !reflect.DeepEqual(whole, got) {
			t.Fatalf("chunk size %d report mismatch\nwhole=%#v\nchunk=%#v", chunkSize, whole, got)
		}
	}
	for seed := int64(1); seed <= 20; seed++ {
		got := parseRandomChunks(t, data, seed)
		if !reflect.DeepEqual(whole, got) {
			t.Fatalf("random seed %d report mismatch\nwhole=%#v\nchunk=%#v", seed, whole, got)
		}
	}
}

func TestThinMachO32And64Endianness(t *testing.T) {
	be32 := buildThin(t, 32, binary.BigEndian, 18, 0, 64)
	report := machoslice.Parse(be32)
	if report.Container != machoslice.ContainerThin32 {
		t.Fatalf("container=%q", report.Container)
	}
	if report.ByteOrder != machoslice.ByteOrderBigEndian {
		t.Fatalf("byte order=%q", report.ByteOrder)
	}
	if len(report.Architectures) != 1 || len(report.Slices) != 1 {
		t.Fatalf("arch=%d slices=%d", len(report.Architectures), len(report.Slices))
	}
	arch := report.Architectures[0]
	if arch.Name != "ppc" || arch.Bits != 32 || !arch.Known || arch.CpuType != 18 {
		t.Fatalf("unexpected architecture %+v", arch)
	}
	slice := report.Slices[0]
	if slice.Offset != 0 || slice.Size != uint64(len(be32)) || slice.End != uint64(len(be32)) || !slice.InBounds {
		t.Fatalf("unexpected thin slice %+v", slice)
	}
	if report.FirstError != nil {
		t.Fatalf("unexpected error %+v", report.FirstError)
	}
	assertChunkEquivalence(t, be32)

	le64 := buildThin(t, 64, binary.LittleEndian, 7|machoslice.CPUArch64, 0x80000003, 128)
	report = machoslice.Parse(le64)
	if report.Container != machoslice.ContainerThin64 || report.ByteOrder != machoslice.ByteOrderLittleEndian {
		t.Fatalf("container=%q order=%q", report.Container, report.ByteOrder)
	}
	arch = report.Architectures[0]
	if arch.Name != "x86_64" || arch.Bits != 64 || arch.CpuSubtype != 0x80000003 || !arch.Known {
		t.Fatalf("unexpected x86_64 architecture %+v", arch)
	}
	if report.FirstError != nil {
		t.Fatalf("unexpected error %+v", report.FirstError)
	}
	assertChunkEquivalence(t, le64)
}

func TestFatSlicesOverlapsZeroOffsetAndUnknownArch(t *testing.T) {
	entries := []archSpec{
		{cpu: 7, subtype: 3, offset: 256, size: 512, align: 2},
		{cpu: 7 | machoslice.CPUArch64, subtype: 0x80000003, offset: 512, size: 512, align: 3},
		{cpu: 12 | machoslice.CPUArch64, subtype: 0, offset: 1024, size: 256, align: 4},
		{cpu: 0xdeadbeef, subtype: 0x12345678, offset: 0, size: 128, align: 0},
		{cpu: 12, subtype: 0, offset: 700, size: 100, align: 2},
	}
	data := buildFat(t, 32, binary.BigEndian, entries, 4096)
	report := machoslice.Parse(data)
	if report.FirstError != nil || len(report.Errors) != 0 {
		t.Fatalf("expected clean report, errors=%+v first=%+v", report.Errors, report.FirstError)
	}
	wantNames := []string{"i386", "x86_64", "arm64", "unknown_0xdeadbeef", "arm"}
	if !reflect.DeepEqual(report.ArchitectureOrder, wantNames) {
		t.Fatalf("architecture order=%v want %v", report.ArchitectureOrder, wantNames)
	}
	if len(report.Slices) != 5 {
		t.Fatalf("slices=%d", len(report.Slices))
	}

	wantRanges := [][2]uint64{
		{256, 768},
		{512, 1024},
		{1024, 1280},
		{0, 128},
		{700, 800},
	}
	for i, want := range wantRanges {
		got := [2]uint64{report.Slices[i].Offset, report.Slices[i].End}
		if got != want || report.Slices[i].Size != want[1]-want[0] {
			t.Fatalf("slice %d range=%v size=%d want %v", i, got, report.Slices[i].Size, want)
		}
		if !report.Slices[i].InBounds {
			t.Fatalf("slice %d marked out of bounds", i)
		}
	}

	unknown := report.Slices[3]
	if unknown.Status != machoslice.SliceUnknownArch || report.Architectures[3].Known {
		t.Fatalf("unknown architecture was not retained correctly: %+v", unknown)
	}

	wantOverlaps := []machoslice.Overlap{
		{A: 0, B: 1, Start: 512, End: 768, Bytes: 256, Relation: machoslice.OverlapPartial},
		{A: 0, B: 4, Start: 700, End: 768, Bytes: 68, Relation: machoslice.OverlapPartial},
		{A: 1, B: 4, Start: 700, End: 800, Bytes: 100, Relation: machoslice.OverlapContainsB},
	}
	if !reflect.DeepEqual(report.Overlaps, wantOverlaps) {
		t.Fatalf("overlaps=%#v want %#v", report.Overlaps, wantOverlaps)
	}
	wantNeighbors := map[int][]int{
		0: {1, 4},
		1: {0, 4},
		2: {},
		3: {},
		4: {0, 1},
	}
	for index, want := range wantNeighbors {
		got := report.Slices[index].Overlaps
		if want == nil {
			want = []int{}
		}
		if !reflect.DeepEqual(got, want) {
			t.Fatalf("slice %d neighbors=%v want %v", index, got, want)
		}
	}
	assertChunkEquivalence(t, data)
}

func TestFat64DecodingAndBoundaryErrors(t *testing.T) {
	valid := buildFat(t, 64, binary.BigEndian, []archSpec{
		{cpu: 7 | machoslice.CPUArch64, subtype: 3, offset: 4096, size: 2048, align: 20},
		{cpu: 12 | machoslice.CPUArch64, subtype: 0, offset: 6144, size: 1024, align: 21, reserved: 7},
	}, 8192)
	report := machoslice.Parse(valid)
	if report.Container != machoslice.ContainerFat64 || report.FirstError != nil {
		t.Fatalf("fat64 report=%+v", report)
	}
	if report.Slices[1].TableOffset != 40 || report.Slices[1].Offset != 6144 || report.Slices[1].Size != 1024 || report.Slices[1].Reserved != 7 {
		t.Fatalf("fat64 second entry wrong: %+v", report.Slices[1])
	}
	assertChunkEquivalence(t, valid)

	offsetOverflow := buildFat(t, 64, binary.LittleEndian, []archSpec{
		{cpu: 7 | machoslice.CPUArch64, offset: 1 << 40, size: 1024, align: 20},
	}, 4096)
	report = machoslice.Parse(offsetOverflow)
	if report.FirstError == nil || report.FirstError.Code != machoslice.ErrSliceOutOfBounds {
		t.Fatalf("expected bounds error, report=%+v", report)
	}
	if report.FirstError.Offset != 16 || report.FirstError.Field != "offset" || report.FirstError.SliceIndex == nil || *report.FirstError.SliceIndex != 0 {
		t.Fatalf("unexpected offset error %+v", report.FirstError)
	}
	if report.Slices[0].Offset != 1<<40 || report.Slices[0].InBounds {
		t.Fatalf("fat64 offset not decoded or validated: %+v", report.Slices[0])
	}
	assertChunkEquivalence(t, offsetOverflow)

	sizeOverflow := buildFat(t, 32, binary.BigEndian, []archSpec{
		{cpu: 7, offset: 100, size: 1000, align: 2},
	}, 512)
	report = machoslice.Parse(sizeOverflow)
	if report.FirstError == nil || report.FirstError.Code != machoslice.ErrSliceOutOfBounds {
		t.Fatalf("expected size bounds error, report=%+v", report)
	}
	if report.FirstError.Offset != 20 || report.FirstError.Field != "size" {
		t.Fatalf("expected size field offset 20, got %+v", report.FirstError)
	}
	assertChunkEquivalence(t, sizeOverflow)
}

func TestCorruptAndTruncatedFatTables(t *testing.T) {
	full := buildFat(t, 32, binary.BigEndian, []archSpec{
		{cpu: 7, offset: 0, size: 0},
		{cpu: 12, offset: 0, size: 0},
		{cpu: 12 | machoslice.CPUArch64, offset: 0, size: 0},
	}, 128)
	truncatedEntry := full[:fatHeaderSizeTest+2*fatArchSizeTest32+7]
	report := machoslice.Parse(truncatedEntry)
	if len(report.Slices) != 2 || len(report.Architectures) != 2 {
		t.Fatalf("confirmed slices=%d arch=%d", len(report.Slices), len(report.Architectures))
	}
	if report.FirstError == nil || report.FirstError.Code != machoslice.ErrTruncatedFatArch {
		t.Fatalf("expected truncated fat_arch error, report=%+v", report.FirstError)
	}
	if report.FirstError.Offset != int64(len(truncatedEntry)) || report.FirstError.StructureOffset != 48 {
		t.Fatalf("bad truncation offsets error=%+v input=%d", report.FirstError, len(truncatedEntry))
	}
	if !report.Truncated {
		t.Fatal("report should mark structural truncation")
	}
	assertChunkEquivalence(t, truncatedEntry)

	hugeCount := append([]byte{}, []byte{0xca, 0xfe, 0xba, 0xbe, 0xff, 0xff, 0xff, 0xff}...)
	entry := make([]byte, fatArchSizeTest32)
	binary.BigEndian.PutUint32(entry[0:4], 7)
	binary.BigEndian.PutUint32(entry[4:8], 3)
	hugeCount = append(hugeCount, entry...)
	report = machoslice.Parse(hugeCount)
	if len(report.Slices) != 1 {
		t.Fatalf("slices=%d want one complete record", len(report.Slices))
	}
	if report.FirstError == nil || report.FirstError.Code != machoslice.ErrTruncatedFatArch {
		t.Fatalf("huge count should stop at EOF without allocation, got %+v", report.FirstError)
	}
	if report.FirstError.StructureOffset != 28 || report.FirstError.Offset != 28 {
		t.Fatalf("unexpected next-record offset %+v", report.FirstError)
	}
	assertChunkEquivalence(t, hugeCount)

	emptyTable := buildFat(t, 32, binary.BigEndian, nil, 8)
	report = machoslice.Parse(emptyTable)
	if report.FirstError == nil || report.FirstError.Code != machoslice.ErrEmptyFatTable || report.FirstError.Offset != 8 {
		t.Fatalf("empty table report=%+v", report.FirstError)
	}
	assertChunkEquivalence(t, emptyTable)
}

func TestInvalidAndShortContainersAreDeterministic(t *testing.T) {
	cases := map[string][]byte{
		"empty":     {},
		"one byte":  {0xca},
		"two bytes": {0xca, 0xfe},
		"bad magic": []byte("this is definitely not a Mach-O file"),
		"elf magic": {0x7f, 'E', 'L', 'F', 2, 1, 1, 0},
	}
	for name, data := range cases {
		t.Run(name, func(t *testing.T) {
			whole := machoslice.Parse(data)
			if whole.FirstError == nil {
				t.Fatalf("expected first error for %q", name)
			}
			again := machoslice.Parse(data)
			if !reflect.DeepEqual(whole, again) {
				t.Fatal("repeated parse differed")
			}
			assertChunkEquivalence(t, data)
		})
	}
}

func TestReportJSONIsStable(t *testing.T) {
	data := buildFat(t, 32, binary.BigEndian, []archSpec{
		{cpu: 7, offset: 64, size: 128},
		{cpu: 12 | machoslice.CPUArch64, offset: 128, size: 256},
	}, 512)
	first, err := json.Marshal(machoslice.Parse(data))
	if err != nil {
		t.Fatal(err)
	}
	second, err := json.Marshal(machoslice.Parse(data))
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(first, second) {
		t.Fatal("JSON reports were not deterministic")
	}
}

func TestStreamingStateRemainsFixedScratch(t *testing.T) {
	parser := machoslice.NewStreamParser()
	bigChunk := make([]byte, 1<<20)
	bigChunk[0] = 0x7f
	parser.Feed(bigChunk)
	if got := parser.ScratchBytes(); got != 32 {
		t.Fatalf("scratch bytes=%d want 32", got)
	}
	report := parser.Finish()
	if report.FirstError == nil || report.FirstError.Code != machoslice.ErrInvalidMagic {
		t.Fatalf("unexpected report %+v", report.FirstError)
	}
}
