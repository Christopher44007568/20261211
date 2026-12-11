package parquet_test

import (
	"path/filepath"
	"testing"

	"pagescan/internal/parquet"
)

func TestScanRealParquetWriterFixtures(t *testing.T) {
	paths, err := filepath.Glob("../../testdata/real/*.parquet")
	if err != nil {
		t.Fatal(err)
	}
	if len(paths) != 4 {
		t.Fatalf("real fixtures = %d, want 4", len(paths))
	}

	expected := map[string]struct {
		pages       int
		version     int
		codec       parquet.Codec
		offsetIndex bool
	}{
		"v1-uncompressed.parquet": {pages: 500, version: 1, codec: parquet.CodecUncompressed, offsetIndex: true},
		"v2-snappy.parquet":       {pages: 314, version: 2, codec: parquet.CodecSnappy, offsetIndex: true},
		"v1-zstd.parquet":         {pages: 159, version: 1, codec: parquet.CodecZstd, offsetIndex: true},
		"v2-gzip.parquet":         {pages: 159, version: 2, codec: parquet.CodecGzip, offsetIndex: true},
	}

	for _, path := range paths {
		name := filepath.Base(path)
		want := expected[name]
		t.Run(name, func(t *testing.T) {
			report, err := parquet.ScanFile(path, parquet.FileOptions{})
			if err != nil {
				t.Fatalf("ScanFile: %v", err)
			}
			if !report.OK {
				t.Fatalf("report errors: %v", report.Errors)
			}
			if len(report.Pages) != want.pages {
				t.Fatalf("pages = %d, want %d", len(report.Pages), want.pages)
			}
			for _, page := range report.Pages {
				if page.DataVersion != want.version {
					t.Fatalf("page %d version = %d, want %d", page.Index, page.DataVersion, want.version)
				}
				if page.Codec != want.codec {
					t.Fatalf("page %d codec = %s, want %s", page.Index, page.Codec, want.codec)
				}
				if !page.HeaderDecoded || !page.Valid {
					t.Fatalf("page %d invalid: %v", page.Index, page.Errors)
				}
			}
			for _, column := range report.Columns {
				if !column.OK {
					t.Fatalf("column %s errors: %v", column.Path, column.Errors)
				}
				if want.offsetIndex && len(column.PageLocations) != column.Pages {
					t.Fatalf("OffsetIndex locations %d != pages %d", len(column.PageLocations), column.Pages)
				}
			}
		})
	}
}
