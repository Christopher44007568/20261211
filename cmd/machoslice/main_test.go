package main

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"testing"

	"machoslice"
)

func writeCLIFatFixture(t *testing.T) string {
	t.Helper()
	data := make([]byte, 512)
	binary.BigEndian.PutUint32(data[0:4], machoslice.MagicFat32)
	binary.BigEndian.PutUint32(data[4:8], 2)
	binary.BigEndian.PutUint32(data[8:12], 7)
	binary.BigEndian.PutUint32(data[12:16], 3)
	binary.BigEndian.PutUint32(data[16:20], 64)
	binary.BigEndian.PutUint32(data[20:24], 128)
	binary.BigEndian.PutUint32(data[24:28], 2)
	binary.BigEndian.PutUint32(data[28:32], 12|machoslice.CPUArch64)
	binary.BigEndian.PutUint32(data[32:36], 0)
	binary.BigEndian.PutUint32(data[36:40], 256)
	binary.BigEndian.PutUint32(data[40:44], 128)
	binary.BigEndian.PutUint32(data[44:48], 3)
	path := filepath.Join(t.TempDir(), "universal.macho")
	if err := os.WriteFile(path, data, 0o600); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestParseCLIChunkOneMatchesWholeReport(t *testing.T) {
	path := writeCLIFatFixture(t)
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}

	var stdout, stderr bytes.Buffer
	code := run([]string{"parse", "--chunk-size", "1", "--format", "json", path}, &stdout, &stderr)
	if code != 0 {
		t.Fatalf("code=%d stderr=%s stdout=%s", code, stderr.String(), stdout.String())
	}

	var got machoslice.Report
	if err := json.Unmarshal(stdout.Bytes(), &got); err != nil {
		t.Fatalf("decode CLI JSON: %v\n%s", err, stdout.String())
	}
	want := *machoslice.Parse(data)
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("CLI report mismatch\ngot=%#v\nwant=%#v", got, want)
	}
}

func TestParseCLIStrictReturnsFailureForCorruptInput(t *testing.T) {
	path := filepath.Join(t.TempDir(), "bad.macho")
	if err := os.WriteFile(path, []byte("not mach-o"), 0o600); err != nil {
		t.Fatal(err)
	}
	var stdout, stderr bytes.Buffer
	code := run([]string{"parse", "--strict", path}, &stdout, &stderr)
	if code != 1 {
		t.Fatalf("code=%d want 1 stderr=%s", code, stderr.String())
	}
	var report machoslice.Report
	if err := json.Unmarshal(stdout.Bytes(), &report); err != nil {
		t.Fatalf("decode JSON: %v", err)
	}
	if report.FirstError == nil || report.FirstError.Code != machoslice.ErrInvalidMagic {
		t.Fatalf("unexpected report %+v", report.FirstError)
	}
}
