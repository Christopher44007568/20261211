package hclstream

import (
	"fmt"
	"io"
)

// StreamParser accepts arbitrary byte chunks. A chunk may be one byte or a
// large burst; parsing decisions depend only on the concatenated byte stream.
// Completed top-level items are parsed as soon as their boundary is reached.
type StreamParser struct {
	splitter      *itemSplitter
	file          *File
	err           error
	finished      bool
	topAttributes map[string]Range
}

// NewStreamParser creates a streaming HCL parser with an empty file.
func NewStreamParser() *StreamParser {
	file := &File{Body: &Body{Items: []Node{}}}
	parser := &StreamParser{file: file, topAttributes: make(map[string]Range)}
	parser.splitter = newItemSplitter(parser.handleItem)
	return parser
}

// Feed supplies the next chunk. It returns the first definitive parse error
// encountered in a completed item. Incomplete constructs remain buffered in
// the current item until Finish supplies the end of stream.
func (p *StreamParser) Feed(chunk []byte) error {
	if p.err != nil {
		return p.err
	}
	if p.finished {
		return &ParseError{
			Kind:    ErrInvalidSyntax,
			Message: "Feed called after Finish",
		}
	}
	if len(chunk) == 0 {
		return nil
	}
	if err := p.splitter.feed(chunk); err != nil {
		p.err = err
		return err
	}
	return nil
}

// Finish flushes the final item and returns the assembled expression tree.
func (p *StreamParser) Finish() (*File, error) {
	if p.finished {
		return p.file, p.err
	}
	p.finished = true
	if p.err == nil {
		if err := p.splitter.finish(); err != nil {
			p.err = err
		}
	}
	if p.err != nil {
		return nil, p.err
	}
	if p.file.Range.Start == (Position{}) {
		p.file.Range.Start = Position{Offset: 0, Line: 1, Column: 1}
	}
	if p.file.Range.End == (Position{}) {
		p.file.Range.End = p.file.Range.Start
	}
	if p.file.Body != nil && p.file.Body.Range.Start == (Position{}) {
		p.file.Body.Range = p.file.Range
	}
	return p.file, nil
}

func (p *StreamParser) handleItem(item Item) error {
	child := newParser(item.Data, item.Base, nil)
	body, _, err := child.parseBody(false, Range{})
	if err != nil {
		return err
	}
	if p.file.Body == nil {
		p.file.Body = &Body{}
	}
	for _, item := range body.Items {
		attribute, ok := item.(*Attribute)
		if !ok {
			continue
		}
		if previous, exists := p.topAttributes[attribute.Name]; exists {
			return &ParseError{
				Kind:    ErrDuplicateAttribute,
				Message: fmt.Sprintf("attribute %q is redefined; previous definition at %s", attribute.Name, previous.Start.String()),
				Range:   attribute.NameRange,
			}
		}
		p.topAttributes[attribute.Name] = attribute.NameRange
	}
	p.file.Body.Items = append(p.file.Body.Items, body.Items...)
	p.file.Comments = append(p.file.Comments, child.comments...)

	if p.file.Range.Start == (Position{}) || item.Base.Offset < p.file.Range.Start.Offset {
		p.file.Range.Start = item.Base
	}
	if item.End.Offset > p.file.Range.End.Offset {
		p.file.Range.End = item.End
	}
	if p.file.Body.Range.Start == (Position{}) || body.Range.Start.Offset < p.file.Body.Range.Start.Offset {
		p.file.Body.Range.Start = body.Range.Start
	}
	if body.Range.End.Offset > p.file.Body.Range.End.Offset {
		p.file.Body.Range.End = body.Range.End
	}
	return nil
}

// Parse parses a complete in-memory document through the same streaming core.
func Parse(data []byte) (*File, error) {
	parser := newParser(data, Position{Offset: 0, Line: 1, Column: 1}, nil)
	body, _, err := parser.parseBody(false, Range{})
	if err != nil {
		return nil, err
	}
	return &File{
		Range:    Range{Start: Position{Offset: 0, Line: 1, Column: 1}, End: parser.current()},
		Body:     body,
		Comments: parser.comments,
	}, nil
}

// ParseChunks feeds the supplied chunks in order and returns the same tree as
// Parse for their concatenation.
func ParseChunks(chunks [][]byte) (*File, error) {
	parser := NewStreamParser()
	for _, chunk := range chunks {
		if err := parser.Feed(chunk); err != nil {
			return nil, err
		}
	}
	return parser.Finish()
}

// ParseReader streams from r using fixed-size reads. The reader is not copied
// into a whole-document buffer by this package.
func ParseReader(r io.Reader) (*File, error) {
	parser := NewStreamParser()
	buffer := make([]byte, 32*1024)
	for {
		n, err := r.Read(buffer)
		if n > 0 {
			if feedErr := parser.Feed(buffer[:n]); feedErr != nil {
				return nil, feedErr
			}
		}
		if err == io.EOF {
			break
		}
		if err != nil {
			return nil, err
		}
	}
	return parser.Finish()
}
