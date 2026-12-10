package hclstream_test

import (
	"reflect"
	"testing"

	"github.com/feedback/hclstream"
)

func TestCRLFAndUTF8ChunkParity(t *testing.T) {
	source := "name = \"héllo\"\r\nresource \"ü\" \"ä\" {\r\n  doc = <<-EOT\r\n    ${x_é}\r\nEOT\r\n}\r\n"
	bulk := parseOK(t, source)
	modes := map[string][][]byte{
		"byte":      byteChunks(source),
		"patterned": patternedChunks(source),
		"random":    randomChunks(source, 424242),
	}
	baseline := canonicalJSON(t, bulk)
	for name, chunks := range modes {
		parsed, err := hclstream.ParseChunks(chunks)
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		if got := canonicalJSON(t, parsed); got != baseline {
			t.Fatalf("%s CRLF/UTF-8 tree differs\n--- bulk ---\n%s\n--- %s ---\n%s", name, baseline, name, got)
		}
	}
}

func TestTopLevelDuplicateAttributeErrorIsChunkStable(t *testing.T) {
	source := "a = 1\na = 2\n"
	_, bulkErr := hclstream.Parse([]byte(source))
	bulkParseErr := parseError(t, bulkErr)

	_, chunkErr := hclstream.ParseChunks(byteChunks(source))
	chunkParseErr := parseError(t, chunkErr)
	if !reflect.DeepEqual(chunkParseErr, bulkParseErr) {
		t.Fatalf("duplicate error mismatch\nbulk=%#v\nchunk=%#v", bulkParseErr, chunkParseErr)
	}
	if bulkParseErr.Kind != hclstream.ErrDuplicateAttribute || bulkParseErr.Range.Start.Offset != 6 {
		t.Fatalf("unexpected duplicate error: %#v", bulkParseErr)
	}
}

func TestHeredocMarkerRejectsTrailingWhitespace(t *testing.T) {
	source := "x = <<EOF \nhello\nEOF\n"
	_, err := hclstream.Parse([]byte(source))
	parseErr := parseError(t, err)
	if parseErr.Kind != hclstream.ErrInvalidSyntax {
		t.Fatalf("expected invalid heredoc header, got %#v", parseErr)
	}
	_, chunkErr := hclstream.ParseChunks(byteChunks(source))
	if !reflect.DeepEqual(parseError(t, chunkErr), parseErr) {
		t.Fatalf("chunk error differs: %#v vs %#v", parseError(t, chunkErr), parseErr)
	}
}

func TestEmptyAndCommentOnlyDocuments(t *testing.T) {
	for _, source := range []string{"", "\n", "# only comment\n", "// line\n/* block */\n"} {
		file := parseOK(t, source)
		if file.Body == nil || len(file.Body.Items) != 0 {
			t.Fatalf("expected empty body for %q, got %#v", source, file.Body)
		}
		chunked, err := hclstream.ParseChunks(byteChunks(source))
		if err != nil {
			t.Fatalf("chunked empty/comment source %q: %v", source, err)
		}
		if canonicalJSON(t, chunked) != canonicalJSON(t, file) {
			t.Fatalf("chunked empty/comment tree differs for %q", source)
		}
	}
}
