package hclstream_test

import (
	"reflect"
	"strings"
	"testing"

	"github.com/feedback/hclstream"
)

func TestChunkModesProduceIdenticalTree(t *testing.T) {
	modes := map[string][][]byte{
		"bulk":      {[]byte(richConfig)},
		"byte":      byteChunks(richConfig),
		"patterned": patternedChunks(richConfig),
		"random-1":  randomChunks(richConfig, 1),
		"random-2":  randomChunks(richConfig, 2),
		"random-99": randomChunks(richConfig, 99),
	}
	results := make(map[string]string, len(modes))
	for name, chunks := range modes {
		file, err := hclstream.ParseChunks(chunks)
		if err != nil {
			t.Fatalf("%s parse failed: %v", name, err)
		}
		results[name] = canonicalJSON(t, file)
	}
	baseline := results["bulk"]
	for name, result := range results {
		if result != baseline {
			t.Fatalf("chunk mode %s tree differs from bulk\n--- bulk ---\n%s\n--- %s ---\n%s", name, baseline, name, result)
		}
	}
}

func TestTruncatedAndInvalidErrorsAreChunkStable(t *testing.T) {
	cases := map[string]string{
		"list":          "x = [\n",
		"object":        "x = {\n  a = 1\n",
		"string":        "x = \"abc\n",
		"heredoc":       "x = <<EOF\nabc\n",
		"block":         "resource \"a\" \"b\" {\n",
		"call":          "x = foo(\n",
		"badComma":      "x = [1,,]\n",
		"missingEquals": "resource \"a\" \"b\"\n",
	}
	for name, source := range cases {
		t.Run(name, func(t *testing.T) {
			_, bulkErr := hclstream.Parse([]byte(source))
			if bulkErr == nil {
				t.Fatal("expected bulk error")
			}
			bulkParseErr := parseError(t, bulkErr)

			chunkModes := map[string][][]byte{
				"byte":      byteChunks(source),
				"patterned": patternedChunks(source),
				"random":    randomChunks(source, int64(len(source)*31+7)),
			}
			for mode, chunks := range chunkModes {
				_, chunkErr := hclstream.ParseChunks(chunks)
				if chunkErr == nil {
					t.Fatalf("%s: expected %s error", mode, name)
				}
				chunkParseErr := parseError(t, chunkErr)
				if !reflect.DeepEqual(chunkParseErr, bulkParseErr) {
					t.Fatalf("%s error mismatch\n bulk: %#v\nchunk: %#v", mode, bulkParseErr, chunkParseErr)
				}
			}
			if bulkParseErr.Range.Start.Offset < 0 || bulkParseErr.Range.Start.Line < 1 {
				t.Fatalf("invalid error position: %#v", bulkParseErr.Range)
			}
		})
	}

	source := "resource \"aws_s3_bucket\" \"example\" {\n  policy = [\n    { statement = [\n      { action = [\"s3:GetObject\", ,] }\n    ] }\n  ]\n}\n"
	_, err := hclstream.Parse([]byte(source))
	parseErr := parseError(t, err)
	if !strings.Contains(parseErr.PathText, `resource "aws_s3_bucket" "example"`) {
		t.Fatalf("error path missing block: %q", parseErr.PathText)
	}
	if !strings.Contains(parseErr.PathText, `attribute "policy"`) || !strings.Contains(parseErr.PathText, "list index [1]") {
		t.Fatalf("error path missing nested location: %q", parseErr.PathText)
	}
}

func TestUnknownStructureIsRejected(t *testing.T) {
	inputs := []string{
		"x = @@@\n",
		"foo = 1 2\n",
		"resource \"x\" { extra token }\n",
		"x = { a = 1 b = 2 }\n",
	}
	for _, source := range inputs {
		if _, err := hclstream.Parse([]byte(source)); err == nil {
			t.Fatalf("expected strict rejection for %q", source)
		}
		if _, err := hclstream.ParseChunks(byteChunks(source)); err == nil {
			t.Fatalf("byte chunks accepted unknown structure for %q", source)
		}
	}
}

func TestStreamFeedThenFinishAPI(t *testing.T) {
	source := "a = 1\nb = [\n  2,\n  3,\n]\n"
	parser := hclstream.NewStreamParser()
	for _, chunk := range byteChunks(source) {
		if err := parser.Feed(chunk); err != nil {
			t.Fatalf("Feed: %v", err)
		}
	}
	file, err := parser.Finish()
	if err != nil {
		t.Fatalf("Finish: %v", err)
	}
	if len(file.Body.Items) != 2 {
		t.Fatalf("expected two attributes, got %d", len(file.Body.Items))
	}
	if _, err := parser.Finish(); err != nil {
		t.Fatalf("second Finish should return cached result: %v", err)
	}
}
