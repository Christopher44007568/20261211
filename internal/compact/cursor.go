package compact

import (
	"errors"
	"io"
)

// DefaultBufferSize is the fixed read-ahead buffer used by the streaming
// decoder. It is intentionally below the 128 KiB working-state budget.
const DefaultBufferSize = 32 * 1024

var (
	// ErrVarintOverflow means a Compact varint used more than ten bytes.
	ErrVarintOverflow = errors.New("compact varint overflow")
	// ErrInvalidFieldType means a field header contains an unknown wire type.
	ErrInvalidFieldType = errors.New("invalid compact field type")
	// ErrLengthOverflow means a length prefix is larger than the supported
	// parser limits.
	ErrLengthOverflow = errors.New("compact length overflow")
)

// Cursor is a bounded byte source for Thrift Compact decoding. Bytes are
// consumed only when the decoder asks for them; bytes read ahead into the
// fixed buffer remain available to Discard or the next header.
type Cursor struct {
	reader   io.Reader
	buffer   []byte
	start    int
	end      int
	consumed int64
}

// NewCursor wraps r with a fixed-size buffer. A non-positive size selects the
// default 32 KiB buffer.
func NewCursor(r io.Reader, size int) *Cursor {
	if size <= 0 {
		size = DefaultBufferSize
	}
	return &Cursor{reader: r, buffer: make([]byte, size)}
}

// BufferCapacity returns the capacity of the reusable read buffer.
func (c *Cursor) BufferCapacity() int {
	return cap(c.buffer)
}

// Consumed returns the number of bytes handed to parser or discard operations.
// Read-ahead bytes still sitting in the internal buffer are not counted.
func (c *Cursor) Consumed() int64 {
	return c.consumed
}

func (c *Cursor) fill() error {
	for {
		n, err := c.reader.Read(c.buffer)
		if n > 0 {
			c.start = 0
			c.end = n
			return nil
		}
		if err != nil {
			return err
		}
	}
}

// ReadByte implements io.ByteReader.
func (c *Cursor) ReadByte() (byte, error) {
	if c.start >= c.end {
		if err := c.fill(); err != nil {
			return 0, err
		}
	}
	b := c.buffer[c.start]
	c.start++
	c.consumed++
	return b, nil
}

// Read fills p from buffered bytes first and then the underlying reader.
func (c *Cursor) Read(p []byte) (int, error) {
	if len(p) == 0 {
		return 0, nil
	}
	total := 0
	for len(p) > 0 {
		if c.start < c.end {
			n := copy(p, c.buffer[c.start:c.end])
			c.start += n
			c.consumed += int64(n)
			p = p[n:]
			total += n
			continue
		}
		if err := c.fill(); err != nil {
			return total, err
		}
	}
	return total, nil
}

// ReadFull reads exactly len(p) bytes.
func (c *Cursor) ReadFull(p []byte) error {
	_, err := io.ReadFull(c, p)
	return err
}

// UnreadByte returns the last byte read by ReadByte to the front of the
// buffered stream. It is used when a one-byte probe is actually the first
// byte of a multi-byte prefix.
func (c *Cursor) UnreadByte() error {
	if c.start == 0 {
		return io.ErrUnexpectedEOF
	}
	c.start--
	c.consumed--
	return nil
}

// Discard consumes n bytes without retaining their contents.
func (c *Cursor) Discard(n int64) error {
	for n > 0 {
		if c.start < c.end {
			available := int64(c.end - c.start)
			take := available
			if n < take {
				take = n
			}
			c.start += int(take)
			c.consumed += take
			n -= take
			continue
		}
		if err := c.fill(); err != nil {
			return err
		}
	}
	return nil
}

// ReadVarint reads an unsigned LEB128-style Compact varint.
func ReadVarint(c *Cursor) (uint64, error) {
	var value uint64
	var shift uint
	for i := 0; i < 10; i++ {
		b, err := c.ReadByte()
		if err != nil {
			return 0, err
		}
		if b < 0x80 {
			if i == 9 && b > 1 {
				return 0, ErrVarintOverflow
			}
			value |= uint64(b) << shift
			return value, nil
		}
		value |= uint64(b&0x7f) << shift
		shift += 7
	}
	return 0, ErrVarintOverflow
}

// ReadZigZag reads a signed Compact integer.
func ReadZigZag(c *Cursor) (int64, error) {
	value, err := ReadVarint(c)
	if err != nil {
		return 0, err
	}
	return int64(value>>1) ^ -int64(value&1), nil
}

// ReadBinary reads a length-prefixed binary/string value.
func ReadBinary(c *Cursor, maxLength int) ([]byte, error) {
	length64, err := ReadVarint(c)
	if err != nil {
		return nil, err
	}
	if length64 > uint64(maxLength) || length64 > uint64(^uint(0)>>1) {
		return nil, ErrLengthOverflow
	}
	length := int(length64)
	if length == 0 {
		return []byte{}, nil
	}
	value := make([]byte, length)
	if err := c.ReadFull(value); err != nil {
		return nil, err
	}
	return value, nil
}
