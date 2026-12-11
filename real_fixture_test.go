package machoslice_test

import (
	"bytes"
	stdmacho "debug/macho"
	"os"
	"testing"

	"machoslice"
)

func TestRealUniversalMachOFixtureMatchesStandardLayout(t *testing.T) {
	data, err := os.ReadFile("testdata/fat-gcc-386-amd64-darwin-exec.macho")
	if err != nil {
		t.Fatal(err)
	}

	report := machoslice.Parse(data)
	if report.FirstError != nil || len(report.Errors) != 0 {
		t.Fatalf("real fixture produced errors: %+v", report.Errors)
	}
	if want := []string{"i386", "x86_64"}; !reflectDeepEqualStrings(report.ArchitectureOrder, want) {
		t.Fatalf("architecture order=%v want %v", report.ArchitectureOrder, want)
	}

	standard, err := stdmacho.NewFatFile(bytes.NewReader(data))
	if err != nil {
		t.Fatalf("standard debug/macho rejected fixture: %v", err)
	}
	if len(standard.Arches) != len(report.Slices) {
		t.Fatalf("standard arches=%d parser slices=%d", len(standard.Arches), len(report.Slices))
	}
	for i, arch := range standard.Arches {
		slice := report.Slices[i]
		if slice.CpuType != uint32(arch.Cpu) || slice.CpuSubtype != arch.SubCpu {
			t.Fatalf("arch %d cpu mismatch parser=(0x%08x,0x%08x) standard=(0x%08x,0x%08x)",
				i, slice.CpuType, slice.CpuSubtype, uint32(arch.Cpu), arch.SubCpu)
		}
		if slice.Offset != uint64(arch.Offset) || slice.Size != uint64(arch.Size) || slice.End != uint64(arch.Offset+arch.Size) {
			t.Fatalf("slice %d range mismatch parser=[%d,%d) size=%d standard offset=%d size=%d",
				i, slice.Offset, slice.End, slice.Size, arch.Offset, arch.Size)
		}
		if int64(slice.TableOffset) != int64(8+i*20) {
			t.Fatalf("slice %d table offset=%d want %d", i, slice.TableOffset, 8+i*20)
		}
	}

	assertChunkEquivalence(t, data)
}

func reflectDeepEqualStrings(got, want []string) bool {
	if len(got) != len(want) {
		return false
	}
	for i := range got {
		if got[i] != want[i] {
			return false
		}
	}
	return true
}
