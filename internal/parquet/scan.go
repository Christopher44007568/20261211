package parquet

import (
	"errors"
	"fmt"
	"io"

	"pagescan/internal/compact"
)

// ScanOptions controls one sequential page-stream scan.
type ScanOptions struct {
	// StartOffset is the absolute file offset corresponding to byte zero of r.
	StartOffset int64

	// Codec supplies the compression context from the column-chunk footer.
	Codec      Codec
	CodecKnown bool

	// BufferSize is the fixed decoder/discard buffer size. Zero selects 32 KiB.
	BufferSize int

	// RegionEnd and FileSize are optional exclusive bounds used to validate
	// body offsets without retaining the input.
	RegionEnd int64
	FileSize  int64

	// OnPage, when non-nil, receives each completed page as it is found.
	// Returning an error stops the scan.
	OnPage func(*Page) error
}

// ChunkReader limits every Read to chunkSize bytes. It is useful for proving
// that arbitrary arrival boundaries do not change scanner results.
type ChunkReader struct {
	reader    io.Reader
	chunkSize int
}

// NewChunkReader wraps r and limits each read to chunkSize bytes.
func NewChunkReader(reader io.Reader, chunkSize int) *ChunkReader {
	if chunkSize <= 0 {
		chunkSize = compact.DefaultBufferSize
	}
	return &ChunkReader{reader: reader, chunkSize: chunkSize}
}

// Read implements io.Reader.
func (r *ChunkReader) Read(p []byte) (int, error) {
	if len(p) > r.chunkSize {
		p = p[:r.chunkSize]
	}
	return r.reader.Read(p)
}

// ScanReader sequentially decodes PageHeaders from r and skips each body by
// its declared compressed_page_size. No page body or complete input is
// retained. The same result is independent of reader chunk boundaries.
func ScanReader(r io.Reader, options ScanOptions) ([]Page, ScanMetrics, error) {
	cursor := compact.NewCursor(r, options.BufferSize)
	pages := make([]Page, 0, 16)
	metrics := ScanMetrics{BufferBytes: cursor.BufferCapacity()}

	for index := 0; ; index++ {
		pageStart := options.StartOffset + cursor.Consumed()
		beforeHeader := cursor.Consumed()

		page, decodeErr := DecodePageHeader(cursor, index, pageStart, options.Codec, options.CodecKnown)
		if decodeErr != nil {
			if errors.Is(decodeErr, io.EOF) && cursor.Consumed() == beforeHeader {
				break
			}
			metrics.BytesConsumed = cursor.Consumed()
			metrics.Pages = len(pages)
			return pages, metrics, decodeErr
		}

		bound := options.RegionEnd
		if bound == 0 {
			bound = options.FileSize
		}
		if bound > 0 && page.EndOffset > bound {
			page.Errors = append(page.Errors, fmt.Sprintf(
				"page body ends at %d beyond bound %d", page.EndOffset, bound))
			page.Valid = false
		}
		if page.BodySize < 0 {
			metrics.BytesConsumed = cursor.Consumed()
			metrics.Pages = len(pages)
			return pages, metrics, fmt.Errorf("page %d has negative body size %d", index, page.BodySize)
		}

		if err := cursor.Discard(int64(page.BodySize)); err != nil {
			metrics.BytesConsumed = cursor.Consumed()
			metrics.Pages = len(pages)
			return pages, metrics, fmt.Errorf(
				"skip page %d body at offset %d size %d: %w",
				index, page.BodyOffset, page.BodySize, err)
		}

		if options.OnPage != nil {
			if err := options.OnPage(page); err != nil {
				metrics.BytesConsumed = cursor.Consumed()
				metrics.Pages = len(pages)
				return pages, metrics, err
			}
		}
		pages = append(pages, *page)
	}

	metrics.BytesConsumed = cursor.Consumed()
	metrics.Pages = len(pages)
	return pages, metrics, nil
}
