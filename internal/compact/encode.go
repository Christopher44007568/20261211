package compact

import (
	"bytes"
	"encoding/binary"
)

// StructEncoder writes one Thrift Compact struct in field-ID order.
type StructEncoder struct {
	buffer bytes.Buffer
	lastID int32
}

// NewStructEncoder creates an empty struct encoder.
func NewStructEncoder() *StructEncoder {
	return &StructEncoder{}
}

// Finish appends the struct stop byte and returns the encoded bytes.
func (e *StructEncoder) Finish() []byte {
	e.buffer.WriteByte(TypeStop)
	return e.buffer.Bytes()
}

func writeVarint(buffer *bytes.Buffer, value uint64) {
	var encoded [10]byte
	n := binary.PutUvarint(encoded[:], value)
	buffer.Write(encoded[:n])
}

func zigzag32(value int32) uint64 {
	return uint64(int64(value)<<1 ^ int64(value>>31))
}

func zigzag64(value int64) uint64 {
	return uint64(value<<1) ^ uint64(value>>63)
}

func (e *StructEncoder) writeFieldHeader(id int32, wireType byte) {
	delta := id - e.lastID
	if delta > 0 && delta <= 15 {
		e.buffer.WriteByte(byte(delta)<<4 | wireType)
	} else {
		e.buffer.WriteByte(wireType)
		writeVarint(&e.buffer, zigzag32(id))
	}
	e.lastID = id
}

// WriteBoolField writes a Compact boolean field. The boolean value is encoded
// in the field header type.
func (e *StructEncoder) WriteBoolField(id int32, value bool) {
	if value {
		e.writeFieldHeader(id, TypeBoolTrue)
	} else {
		e.writeFieldHeader(id, TypeBoolFalse)
	}
}

// WriteByteField writes an i8 field.
func (e *StructEncoder) WriteByteField(id int32, value byte) {
	e.writeFieldHeader(id, TypeByte)
	e.buffer.WriteByte(value)
}

// WriteI32Field writes an i16/i32/enum field.
func (e *StructEncoder) WriteI32Field(id int32, value int32) {
	e.writeFieldHeader(id, TypeI32)
	writeVarint(&e.buffer, zigzag32(value))
}

// WriteI64Field writes an i64 field.
func (e *StructEncoder) WriteI64Field(id int32, value int64) {
	e.writeFieldHeader(id, TypeI64)
	writeVarint(&e.buffer, zigzag64(value))
}

// WriteBinaryField writes a binary or string field.
func (e *StructEncoder) WriteBinaryField(id int32, value []byte) {
	e.writeFieldHeader(id, TypeBinary)
	writeVarint(&e.buffer, uint64(len(value)))
	e.buffer.Write(value)
}

// WriteStructField writes a nested struct whose Finish bytes are supplied.
func (e *StructEncoder) WriteStructField(id int32, encodedStruct []byte) {
	e.writeFieldHeader(id, TypeStruct)
	e.buffer.Write(encodedStruct)
}

func writeListHeader(buffer *bytes.Buffer, count int, elementType byte) {
	if count < 15 {
		buffer.WriteByte(byte(count)<<4 | elementType)
		return
	}
	buffer.WriteByte(0xf0 | elementType)
	writeVarint(buffer, uint64(count))
}

// WriteI32ListField writes a list of i32/enum values.
func (e *StructEncoder) WriteI32ListField(id int32, values []int32) {
	e.writeFieldHeader(id, TypeList)
	writeListHeader(&e.buffer, len(values), TypeI32)
	for _, value := range values {
		writeVarint(&e.buffer, zigzag32(value))
	}
}

// WriteI64ListField writes a list of i64 values.
func (e *StructEncoder) WriteI64ListField(id int32, values []int64) {
	e.writeFieldHeader(id, TypeList)
	writeListHeader(&e.buffer, len(values), TypeI64)
	for _, value := range values {
		writeVarint(&e.buffer, zigzag64(value))
	}
}

// WriteBinaryListField writes a list of binary/string values.
func (e *StructEncoder) WriteBinaryListField(id int32, values [][]byte) {
	e.writeFieldHeader(id, TypeList)
	writeListHeader(&e.buffer, len(values), TypeBinary)
	for _, value := range values {
		writeVarint(&e.buffer, uint64(len(value)))
		e.buffer.Write(value)
	}
}

// WriteStructListField writes a list of encoded nested structs.
func (e *StructEncoder) WriteStructListField(id int32, encodedStructs [][]byte) {
	e.writeFieldHeader(id, TypeList)
	writeListHeader(&e.buffer, len(encodedStructs), TypeStruct)
	for _, encoded := range encodedStructs {
		e.buffer.Write(encoded)
	}
}
