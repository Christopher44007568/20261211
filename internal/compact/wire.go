package compact

import (
	"encoding/binary"
	"fmt"
	"math"
)

// Compact protocol wire types.
const (
	TypeStop        byte = 0x00
	TypeBoolTrue    byte = 0x01
	TypeBoolFalse   byte = 0x02
	TypeByte        byte = 0x03
	TypeI16         byte = 0x04
	TypeI32         byte = 0x05
	TypeI64         byte = 0x06
	TypeDouble      byte = 0x07
	TypeBinary      byte = 0x08
	TypeList        byte = 0x09
	TypeSet         byte = 0x0A
	TypeMap         byte = 0x0B
	TypeStruct      byte = 0x0C
	TypeBoolElement byte = 0x01
)

// FieldHeader describes one Compact struct field header.
type FieldHeader struct {
	ID   int32
	Type byte
	Stop bool
}

// ReadFieldHeader reads a field header. lastID is the previous field ID in
// the same struct and is updated for delta-encoded headers.
func ReadFieldHeader(c *Cursor, lastID *int32) (FieldHeader, error) {
	raw, err := c.ReadByte()
	if err != nil {
		return FieldHeader{}, err
	}
	if raw == TypeStop {
		return FieldHeader{Stop: true}, nil
	}

	wireType := raw & 0x0f
	delta := int32(raw >> 4)
	header := FieldHeader{Type: wireType}
	if delta == 0 {
		id, err := ReadZigZag(c)
		if err != nil {
			return FieldHeader{}, err
		}
		header.ID = int32(id)
	} else {
		header.ID = *lastID + delta
	}
	*lastID = header.ID
	if !ValidFieldType(wireType) {
		return header, fmt.Errorf("%w: 0x%02x", ErrInvalidFieldType, wireType)
	}
	return header, nil
}

// ValidFieldType reports whether t is a Compact value/field wire type.
func ValidFieldType(t byte) bool {
	switch t {
	case TypeBoolTrue, TypeBoolFalse, TypeByte, TypeI16, TypeI32, TypeI64,
		TypeDouble, TypeBinary, TypeList, TypeSet, TypeMap, TypeStruct:
		return true
	default:
		return false
	}
}

// ValidElementType reports whether t is a valid collection element wire type.
// Collection booleans use the same numeric compact type as boolean field
// headers but are encoded as an explicit byte.
func ValidElementType(t byte) bool {
	return ValidFieldType(t)
}

// ReadI32 reads a zigzag-encoded 32-bit integer.
func ReadI32(c *Cursor) (int32, error) {
	value, err := ReadZigZag(c)
	return int32(value), err
}

// ReadI64 reads a zigzag-encoded 64-bit integer.
func ReadI64(c *Cursor) (int64, error) {
	return ReadZigZag(c)
}

// ReadDouble reads a little-endian IEEE-754 double.
func ReadDouble(c *Cursor) (float64, error) {
	var raw [8]byte
	if err := c.ReadFull(raw[:]); err != nil {
		return 0, err
	}
	return math.Float64frombits(binary.LittleEndian.Uint64(raw[:])), nil
}

// SkipStruct consumes a complete Compact struct, including its stop byte.
func SkipStruct(c *Cursor) error {
	lastID := int32(0)
	for {
		header, err := ReadFieldHeader(c, &lastID)
		if err != nil {
			return err
		}
		if header.Stop {
			return nil
		}
		if err := SkipFieldValue(c, header.Type); err != nil {
			return fmt.Errorf("skip field %d: %w", header.ID, err)
		}
	}
}

// SkipFieldValue consumes one value whose field-header type is t. Boolean
// field values are carried by the header type itself.
func SkipFieldValue(c *Cursor, t byte) error {
	switch t {
	case TypeBoolTrue, TypeBoolFalse:
		return nil
	case TypeByte:
		_, err := c.ReadByte()
		return err
	case TypeI16, TypeI32, TypeI64:
		_, err := ReadZigZag(c)
		return err
	case TypeDouble:
		return c.Discard(8)
	case TypeBinary:
		length, err := ReadVarint(c)
		if err != nil {
			return err
		}
		return c.Discard(int64(length))
	case TypeList, TypeSet:
		return SkipList(c)
	case TypeMap:
		return SkipMap(c)
	case TypeStruct:
		return SkipStruct(c)
	default:
		return fmt.Errorf("%w: 0x%02x", ErrInvalidFieldType, t)
	}
}

// ReadListHeader reads a Compact list/set header and returns count and
// element wire type.
func ReadListHeader(c *Cursor) (int, byte, error) {
	raw, err := c.ReadByte()
	if err != nil {
		return 0, 0, err
	}
	count := int(raw >> 4)
	elementType := raw & 0x0f
	if count == 15 {
		size, err := ReadVarint(c)
		if err != nil {
			return 0, 0, err
		}
		if size > uint64(^uint(0)>>1) {
			return 0, 0, ErrLengthOverflow
		}
		count = int(size)
	}
	if !ValidElementType(elementType) {
		return 0, 0, fmt.Errorf("%w: list element 0x%02x", ErrInvalidFieldType, elementType)
	}
	return count, elementType, nil
}

// SkipList consumes a Compact list or set.
func SkipList(c *Cursor) error {
	count, elementType, err := ReadListHeader(c)
	if err != nil {
		return err
	}
	for i := 0; i < count; i++ {
		if err := SkipElement(c, elementType); err != nil {
			return fmt.Errorf("list element %d: %w", i, err)
		}
	}
	return nil
}

// SkipElement consumes one list/set element. Collection element booleans use
// an explicit byte rather than the specialized boolean field header types.
func SkipElement(c *Cursor, t byte) error {
	if t == TypeBoolElement {
		_, err := c.ReadByte()
		return err
	}
	return SkipFieldValue(c, t)
}

// SkipMap consumes a Compact map.
func SkipMap(c *Cursor) error {
	first, err := c.ReadByte()
	if err != nil {
		return err
	}
	if first == 0 {
		return nil
	}
	if err := c.UnreadByte(); err != nil {
		return err
	}
	countValue, err := ReadVarint(c)
	if err != nil {
		return err
	}
	if countValue > uint64(^uint(0)>>1) {
		return ErrLengthOverflow
	}
	count := int(countValue)
	typeByte, err := c.ReadByte()
	if err != nil {
		return err
	}
	keyType := typeByte >> 4
	valueType := typeByte & 0x0f
	if !ValidElementType(keyType) || !ValidElementType(valueType) {
		return fmt.Errorf("%w: map types 0x%02x/0x%02x", ErrInvalidFieldType, keyType, valueType)
	}
	for i := 0; i < count; i++ {
		if err := SkipElement(c, keyType); err != nil {
			return fmt.Errorf("map key %d: %w", i, err)
		}
		if err := SkipElement(c, valueType); err != nil {
			return fmt.Errorf("map value %d: %w", i, err)
		}
	}
	return nil
}
