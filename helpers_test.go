package hclstream_test

import (
	"encoding/json"
	"errors"
	"math/rand"
	"testing"

	"github.com/feedback/hclstream"
)

const richConfig = `# Top comment with } and (
// Line comment with [
/* Block comment
   with multiple lines and braces } */
terraform {
  required_version = ">= 1.0"
}

resource "aws_instance" "web" {
  ami = "ami-1234"
  count = 3
  enabled = true
  tags = {
    Name = "web"
    Ports = [80, 443]
  }
  lifecycle {
    create_before_destroy = true
  }
}

items = [
  { name = "a", values = [1, 2] },
  { name = "b", active = false }
]

template = <<-EOT
  Hello ${name}!
  Expression ${foo(bar["x"], (1 + 2))}
  brackets ) ] } stay in template
EOT

quoted = "paren ${(a + b) * c} and )]"
`

func parseOK(t *testing.T, source string) *hclstream.File {
	t.Helper()
	file, err := hclstream.Parse([]byte(source))
	if err != nil {
		t.Fatalf("Parse failed: %v\nsource:\n%s", err, source)
	}
	return file
}

func canonicalJSON(t *testing.T, value any) string {
	t.Helper()
	data, err := json.MarshalIndent(value, "", "  ")
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	return string(data)
}

func byteChunks(source string) [][]byte {
	chunks := make([][]byte, 0, len(source))
	for i := 0; i < len(source); i++ {
		chunks = append(chunks, []byte{source[i]})
	}
	return chunks
}

func patternedChunks(source string) [][]byte {
	sizes := []int{1, 2, 3, 5, 8, 13, 64, 256, 4096}
	var chunks [][]byte
	for start, sizeIndex := 0, 0; start < len(source); sizeIndex++ {
		size := sizes[sizeIndex%len(sizes)]
		end := min(start+size, len(source))
		chunks = append(chunks, []byte(source[start:end]))
		start = end
	}
	return chunks
}

func randomChunks(source string, seed int64) [][]byte {
	rng := rand.New(rand.NewSource(seed))
	var chunks [][]byte
	for start := 0; start < len(source); {
		size := 1 + rng.Intn(97)
		end := min(start+size, len(source))
		chunks = append(chunks, []byte(source[start:end]))
		start = end
	}
	return chunks
}

func parseError(t *testing.T, err error) *hclstream.ParseError {
	t.Helper()
	var parseErr *hclstream.ParseError
	if !errors.As(err, &parseErr) {
		t.Fatalf("expected *hclstream.ParseError, got %T: %v", err, err)
	}
	return parseErr
}
