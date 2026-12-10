package dwarfline

import (
	"bytes"
	"encoding/binary"
	"errors"
	"io"
)

// cursor is the only byte source used by the line state machine. The same
// parser therefore has identical offset behavior for an in-memory slice and
// for an io.Reader delivered in arbitrary chunks.
type cursor struct {
	data []byte
	r    io.Reader
	buf  []byte
	pos  int
	n    int
	off  int64

	hasLimit bool
	limit    int64
	eof      bool
}

func newBytesCursor(data []byte) *cursor {
	return &cursor{data: data, limit: int64(len(data)), hasLimit: true}
}

func newReaderCursor(r io.Reader) *cursor {
	return &cursor{r: r, buf: make([]byte, 64*1024)}
}

func (c *cursor) Offset() int64 { return c.off }

func (c *cursor) SetLimit(end int64) {
	c.limit = end
	c.hasLimit = true
}

func (c *cursor) ClearLimit() {
	c.hasLimit = false
	c.limit = 0
}

func (c *cursor) AtLimit() bool {
	return c.hasLimit && c.off >= c.limit
}

func (c *cursor) fill() {
	for {
		n, err := c.r.Read(c.buf)
		c.n = n
		c.pos = 0
		if n > 0 {
			return
		}
		if err != nil {
			c.eof = true
			return
		}
	}
}

func (c *cursor) readByte() (byte, error) {
	if c.hasLimit && c.off >= c.limit {
		return 0, io.EOF
	}
	if c.data != nil {
		if int(c.off) >= len(c.data) {
			return 0, io.EOF
		}
		b := c.data[c.off]
		c.off++
		return b, nil
	}
	if c.r == nil {
		return 0, io.EOF
	}
	if c.pos >= c.n {
		if c.eof {
			return 0, io.EOF
		}
		c.fill()
		if c.n == 0 {
			return 0, io.EOF
		}
	}
	b := c.buf[c.pos]
	c.pos++
	c.off++
	return b, nil
}

// readSlice returns a slice backed by the cursor storage when possible. The
// returned slice is only used while decoding the current field.
func (c *cursor) readSlice(n int) ([]byte, error) {
	if n < 0 {
		return nil, io.ErrUnexpectedEOF
	}
	start := c.off
	if c.hasLimit && start+int64(n) > c.limit {
		return nil, io.EOF
	}
	if c.data != nil {
		if start+int64(n) > int64(len(c.data)) {
			return nil, io.EOF
		}
		result := c.data[start : start+int64(n)]
		c.off += int64(n)
		return result, nil
	}
	if c.r == nil {
		return nil, io.EOF
	}
	if c.pos+n <= c.n {
		result := c.buf[c.pos : c.pos+n]
		c.pos += n
		c.off += int64(n)
		return result, nil
	}

	result := make([]byte, n)
	copied := copy(result, c.buf[c.pos:c.n])
	c.pos = c.n
	c.off += int64(copied)
	if copied < n {
		_, err := io.ReadFull(c.r, result[copied:])
		if err != nil {
			c.eof = true
			return nil, err
		}
		c.off += int64(n - copied)
	}
	return result, nil
}

func (c *cursor) readUint(n int, order binary.ByteOrder) (uint64, error) {
	data, err := c.readSlice(n)
	if err != nil {
		return 0, err
	}
	switch n {
	case 1:
		return uint64(data[0]), nil
	case 2:
		return uint64(order.Uint16(data)), nil
	case 4:
		return uint64(order.Uint32(data)), nil
	case 8:
		return order.Uint64(data), nil
	default:
		var value uint64
		for i := n - 1; i >= 0; i-- {
			value = value<<8 | uint64(data[i])
		}
		return value, nil
	}
}

func (c *cursor) readULEB128() (uint64, int64, error) {
	start := c.off
	var value uint64
	var shift uint
	for i := 0; i < 10; i++ {
		byteOffset := c.off
		b, err := c.readByte()
		if err != nil {
			return 0, start, err
		}
		if i == 9 && b&0x80 != 0 {
			return 0, byteOffset, ErrLEBOverflow
		}
		payload := uint64(b & 0x7f)
		if i == 9 {
			if payload > 1 {
				return 0, byteOffset, ErrLEBOverflow
			}
			value |= payload << 63
			return value, start, nil
		}
		value |= payload << shift
		if b&0x80 == 0 {
			return value, start, nil
		}
		shift += 7
	}
	return 0, start, ErrLEBOverflow
}

func (c *cursor) readSLEB128() (int64, int64, error) {
	start := c.off
	var value uint64
	var shift uint
	for i := 0; i < 10; i++ {
		byteOffset := c.off
		b, err := c.readByte()
		if err != nil {
			return 0, start, err
		}
		if i == 9 && b&0x80 != 0 {
			return 0, byteOffset, ErrLEBOverflow
		}
		payload := uint64(b & 0x7f)
		value |= payload << shift
		if b&0x80 == 0 {
			if i < 9 && b&0x40 != 0 {
				value |= ^uint64(0) << (shift + 6)
			}
			return int64(value), start, nil
		}
		shift += 7
	}
	return 0, start, ErrLEBOverflow
}

var ErrLEBOverflow = errors.New("LEB128 value does not fit in 64 bits")

func (c *cursor) readCString() (string, int64, error) {
	start := c.off
	if c.data != nil {
		end := len(c.data)
		if c.hasLimit && c.limit < int64(end) {
			end = int(c.limit)
		}
		relative := bytes.IndexByte(c.data[c.off:end], 0)
		if relative < 0 {
			return "", start, io.EOF
		}
		name := string(c.data[c.off : c.off+int64(relative)])
		c.off += int64(relative + 1)
		return name, start, nil
	}

	var name []byte
	for {
		b, err := c.readByte()
		if err != nil {
			return string(name), start, err
		}
		if b == 0 {
			return string(name), start, nil
		}
		name = append(name, b)
	}
}

func (c *cursor) skip(n int64) error {
	if n < 0 {
		return io.ErrUnexpectedEOF
	}
	end := c.off + n
	if c.hasLimit && end > c.limit {
		return io.EOF
	}
	if c.data != nil {
		if end > int64(len(c.data)) {
			c.off = int64(len(c.data))
			return io.EOF
		}
		c.off = end
		return nil
	}

	if c.pos < c.n {
		available := int64(c.n - c.pos)
		take := minInt64(n, available)
		c.pos += int(take)
		c.off += take
		n -= take
	}

	discard := make([]byte, 32*1024)
	for n > 0 {
		chunk := minInt64(n, int64(len(discard)))
		_, err := io.ReadFull(c.r, discard[:chunk])
		c.off += chunk
		n -= chunk
		if err != nil {
			c.eof = true
			return err
		}
	}
	return nil
}

func (c *cursor) skipTo(end int64) error {
	if end < c.off {
		return io.ErrUnexpectedEOF
	}
	return c.skip(end - c.off)
}

func minInt64(a, b int64) int64 {
	if a < b {
		return a
	}
	return b
}
