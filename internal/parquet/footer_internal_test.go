package parquet

import "testing"

func TestValidateFooterOffsetMismatch(t *testing.T) {
	column := FooterColumn{DataPageOffset: 100}
	pages := []Page{{Type: PageTypeData, StreamOffset: 200}}
	report := ColumnReport{OK: true, Errors: []string{}}
	validateFooterOffsets(column, pages, &report)
	if report.OK {
		t.Fatal("wrong data page offset was not detected")
	}
	if len(report.Errors) == 0 {
		t.Fatal("expected an offset mismatch error")
	}
}
