package hclstream

import "fmt"

// Position is a zero-based byte offset together with one-based line and
// byte-column coordinates. Byte columns keep chunk-boundary behavior stable
// for UTF-8 input.
type Position struct {
	Offset int `json:"offset"`
	Line   int `json:"line"`
	Column int `json:"column"`
}

func (p Position) String() string {
	return fmt.Sprintf("line %d column %d (byte %d)", p.Line, p.Column, p.Offset)
}

// Range is a half-open source range. End points just after the final byte.
type Range struct {
	Start Position `json:"start"`
	End   Position `json:"end"`
}

func (r Range) String() string {
	return r.Start.String() + ".." + r.End.String()
}

func rangeBetween(start, end Position) Range {
	return Range{Start: start, End: end}
}
