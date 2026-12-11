package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"

	"pagescan/internal/parquet"
)

type manifestPage struct {
	Type          string `json:"type"`
	TypeCode      int32  `json:"type_code"`
	Encoding      string `json:"encoding"`
	EncodingCode  int32  `json:"encoding_code"`
	Offset        int64  `json:"offset"`
	HeaderLength  int    `json:"header_length"`
	BodyOffset    int64  `json:"body_offset"`
	BodySize      int32  `json:"body_size"`
	EndOffset     int64  `json:"end_offset"`
	TotalPageSize int64  `json:"total_page_size"`
}

type manifestColumn struct {
	Path              []string       `json:"path"`
	Codec             string         `json:"compression"`
	CodecCode         int32          `json:"compression_code"`
	StartOffset       int64          `json:"start_offset"`
	TotalCompressed   int64          `json:"total_compressed_size"`
	OffsetIndexOffset int64          `json:"offset_index_offset,omitempty"`
	OffsetIndexLength int32          `json:"offset_index_length,omitempty"`
	Pages             []manifestPage `json:"pages"`
}

type manifest struct {
	File         string           `json:"file"`
	FileSize     int64            `json:"file_size"`
	FooterOffset int64            `json:"footer_offset"`
	FooterLength int64            `json:"footer_length"`
	Columns      []manifestColumn `json:"columns"`
}

func main() {
	out := flag.String("out", "", "output Parquet-layout fixture path")
	scenario := flag.String("scenario", "rich", "fixture scenario: rich or small")
	manifestPath := flag.String("manifest", "", "optional JSON manifest output path")
	flag.Parse()
	if *out == "" {
		fmt.Fprintln(os.Stderr, "mkparquet requires --out")
		os.Exit(2)
	}

	options, err := fixtureOptions(*scenario)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(2)
	}
	if err := os.MkdirAll(filepath.Dir(*out), 0o755); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	file, err := os.Create(*out)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	result, buildErr := parquet.BuildParquet(file, options)
	closeErr := file.Close()
	if buildErr != nil {
		fmt.Fprintln(os.Stderr, buildErr)
		os.Exit(1)
	}
	if closeErr != nil {
		fmt.Fprintln(os.Stderr, closeErr)
		os.Exit(1)
	}

	if *manifestPath != "" {
		if err := writeManifest(*manifestPath, *out, result, options); err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
	}
	fmt.Printf("wrote %s (%d bytes, %d columns, %d pages)\n",
		*out, result.FileSize, len(result.Columns), countPages(result))
}

func countPages(result *parquet.BuildResult) int {
	total := 0
	for _, column := range result.Columns {
		total += len(column.Pages)
	}
	return total
}

func fixtureOptions(scenario string) (parquet.FixtureOptions, error) {
	zero := int64(0)
	one := int64(1)
	four := int64(4)
	trueValue := true

	switch scenario {
	case "small":
		return parquet.FixtureOptions{
			Columns: []parquet.FixtureColumn{{
				Path:  []string{"value"},
				Codec: parquet.CodecUncompressed,
				Pages: []parquet.FixturePage{{
					Type:         parquet.PageTypeDataV2,
					Encoding:     parquet.EncodingPlain,
					NumValues:    2,
					NumNulls:     0,
					NumRows:      2,
					BodySize:     32,
					IsCompressed: &trueValue,
					Statistics: &parquet.FixtureStatistics{
						NullCount: &zero,
						MinValue:  []byte("a"),
						MaxValue:  []byte("b"),
					},
				}},
			}},
		}, nil
	case "rich":
		return parquet.FixtureOptions{
			FileVersion: 1,
			Columns: []parquet.FixtureColumn{
				{
					Path:               []string{"id"},
					PhysicalType:       int32(parquet.PhysicalInt64),
					Codec:              parquet.CodecUncompressed,
					IncludeOffsetIndex: true,
					Pages: []parquet.FixturePage{
						{Type: parquet.PageTypeDictionary, Encoding: parquet.EncodingPlain, NumValues: 4, BodySize: 64},
						{
							Type:      parquet.PageTypeData,
							Encoding:  parquet.EncodingRLEDictionary,
							NumValues: 4,
							BodySize:  128,
							Statistics: &parquet.FixtureStatistics{
								NullCount: &zero, DistinctCount: &four,
								MinValue: []byte("a"), MaxValue: []byte("d"),
							},
						},
						{
							Type: parquet.PageTypeDataV2, Encoding: parquet.EncodingDeltaBinaryPacked,
							NumValues: 8, NumNulls: 1, NumRows: 8, BodySize: 96,
							IsCompressed: &trueValue,
							Statistics:   &parquet.FixtureStatistics{NullCount: &one, MinValue: []byte("2026"), MaxValue: []byte("2027")},
						},
					},
				},
				{
					Path:               []string{"payload", "name"},
					PhysicalType:       int32(parquet.PhysicalByteArray),
					Codec:              parquet.CodecZstd,
					IncludeOffsetIndex: true,
					Pages: []parquet.FixturePage{{
						Type: parquet.PageTypeData, Encoding: parquet.Encoding(99),
						NumValues: 2, BodySize: 40,
					}},
				},
			},
		}, nil
	default:
		return parquet.FixtureOptions{}, fmt.Errorf("unknown scenario %q", scenario)
	}
}

func writeManifest(path, fixturePath string, result *parquet.BuildResult, options parquet.FixtureOptions) error {
	manifest := manifest{
		File:         fixturePath,
		FileSize:     result.FileSize,
		FooterOffset: result.FooterOffset,
		FooterLength: result.FooterLength,
		Columns:      make([]manifestColumn, 0, len(result.Columns)),
	}
	for i, built := range result.Columns {
		column := manifestColumn{
			Path:              append([]string(nil), built.Spec.Path...),
			Codec:             built.Spec.Codec.String(),
			CodecCode:         int32(built.Spec.Codec),
			StartOffset:       built.StartOffset,
			TotalCompressed:   built.TotalCompressed,
			OffsetIndexOffset: built.OffsetIndexOffset,
			OffsetIndexLength: built.OffsetIndexLength,
			Pages:             make([]manifestPage, 0, len(built.Pages)),
		}
		if len(column.Path) == 0 && i < len(options.Columns) {
			column.Path = options.Columns[i].Path
		}
		for _, page := range built.Pages {
			column.Pages = append(column.Pages, manifestPage{
				Type:          page.Spec.Type.String(),
				TypeCode:      int32(page.Spec.Type),
				Encoding:      page.Spec.Encoding.String(),
				EncodingCode:  int32(page.Spec.Encoding),
				Offset:        page.Offset,
				HeaderLength:  page.HeaderLength,
				BodyOffset:    page.BodyOffset,
				BodySize:      page.BodySize,
				EndOffset:     page.EndOffset,
				TotalPageSize: int64(page.Location.TotalPageSize),
			})
		}
		manifest.Columns = append(manifest.Columns, column)
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	data, err := json.MarshalIndent(manifest, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(path, data, 0o644)
}
