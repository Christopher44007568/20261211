package hclstream

import (
	"fmt"
)

type parser struct {
	src      []byte
	base     Position
	pos      int
	line     int
	column   int
	path     []PathSegment
	comments []Comment
}

func newParser(src []byte, base Position, path []PathSegment) *parser {
	return &parser{
		src:    src,
		base:   base,
		line:   base.Line,
		column: base.Column,
		path:   append([]PathSegment(nil), path...),
	}
}

func (p *parser) current() Position {
	return Position{Offset: p.base.Offset + p.pos, Line: p.line, Column: p.column}
}

func (p *parser) atEnd() bool {
	return p.pos >= len(p.src)
}

func (p *parser) peek() byte {
	if p.pos < len(p.src) {
		return p.src[p.pos]
	}
	return 0
}

func (p *parser) peekAt(offset int) byte {
	index := p.pos + offset
	if index >= 0 && index < len(p.src) {
		return p.src[index]
	}
	return 0
}

func (p *parser) advance() byte {
	if p.pos >= len(p.src) {
		return 0
	}
	b := p.src[p.pos]
	p.pos++
	if b == '\n' {
		p.line++
		p.column = 1
	} else {
		p.column++
	}
	return b
}

func (p *parser) errorAt(kind ErrorKind, at Position, message string) *ParseError {
	return &ParseError{
		Kind:     kind,
		Message:  message,
		Range:    Range{Start: at, End: at},
		Path:     append([]PathSegment(nil), p.path...),
		PathText: formatPath(p.path),
	}
}

func (p *parser) errorRange(kind ErrorKind, start, end Position, format string, args ...any) *ParseError {
	return &ParseError{
		Kind:     kind,
		Message:  fmt.Sprintf(format, args...),
		Range:    Range{Start: start, End: end},
		Path:     append([]PathSegment(nil), p.path...),
		PathText: formatPath(p.path),
	}
}

func (p *parser) failExpected(at Position, expected string) error {
	found := "end of input"
	if !p.atEnd() {
		found = fmt.Sprintf("%q", string(p.peek()))
	}
	return p.errorRange(ErrExpectedToken, at, at, "expected %s, found %s", expected, found)
}

// skipTrivia consumes whitespace and comments. It reports whether a newline
// was crossed so object separators can distinguish line breaks from spaces.
func (p *parser) skipTrivia() bool {
	crossedNewline := false
	for !p.atEnd() {
		b := p.peek()
		switch b {
		case ' ', '\t', '\r':
			p.advance()
		case '\n':
			p.advance()
			crossedNewline = true
		case '#':
			start := p.current()
			startLocal := p.pos
			for !p.atEnd() && p.peek() != '\n' {
				p.advance()
			}
			p.comments = append(p.comments, Comment{
				Kind:  "hash",
				Text:  string(p.src[startLocal:p.pos]),
				Range: Range{Start: start, End: p.current()},
			})
		case '/':
			if p.peekAt(1) == '/' {
				start := p.current()
				startLocal := p.pos
				p.advance()
				p.advance()
				for !p.atEnd() && p.peek() != '\n' {
					p.advance()
				}
				p.comments = append(p.comments, Comment{
					Kind:  "line",
					Text:  string(p.src[startLocal:p.pos]),
					Range: Range{Start: start, End: p.current()},
				})
			} else if p.peekAt(1) == '*' {
				start := p.current()
				startLocal := p.pos
				p.advance()
				p.advance()
				for !p.atEnd() {
					if p.peek() == '*' && p.peekAt(1) == '/' {
						p.advance()
						p.advance()
						break
					}
					if p.peek() == '\n' {
						crossedNewline = true
					}
					p.advance()
				}
				p.comments = append(p.comments, Comment{
					Kind:  "block",
					Text:  string(p.src[startLocal:p.pos]),
					Range: Range{Start: start, End: p.current()},
				})
			} else {
				return crossedNewline
			}
		default:
			return crossedNewline
		}
	}
	return crossedNewline
}

func isIdentStart(b byte) bool {
	return b == '_' || (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z') || b >= 0x80
}

func isIdentPart(b byte) bool {
	return isIdentStart(b) || (b >= '0' && b <= '9') || b == '-'
}

func (p *parser) parseIdent() (string, Range, error) {
	start := p.current()
	startLocal := p.pos
	if !isIdentStart(p.peek()) {
		return "", Range{}, p.failExpected(start, "an identifier")
	}
	for !p.atEnd() && isIdentPart(p.peek()) {
		p.advance()
	}
	end := p.current()
	return string(p.src[startLocal:p.pos]), Range{Start: start, End: end}, nil
}

func (p *parser) pushPath(segment PathSegment) {
	p.path = append(p.path, segment)
}

func (p *parser) popPath(length int) {
	p.path = p.path[:length]
}

func blockDisplayName(block *Block) string {
	name := block.Type
	for _, label := range block.Labels {
		if label.Quoted {
			name += " " + fmt.Sprintf("%q", label.Value)
		} else {
			name += " " + label.Value
		}
	}
	return name
}

// parseBody parses a sequence of attributes and blocks until EOF. When
// stopAtBrace is true it consumes the matching closing brace and returns it.
func (p *parser) parseBody(stopAtBrace bool, openRange Range) (*Body, Range, error) {
	body := &Body{Items: []Node{}}
	body.Range.Start = p.current()
	attributes := make(map[string]Range)
	p.skipTrivia()

	for !p.atEnd() {
		p.skipTrivia()
		if p.peek() == '}' {
			if !stopAtBrace {
				at := p.current()
				return nil, Range{}, p.errorAt(ErrUnexpectedToken, at, "unexpected closing brace")
			}
			closeStart := p.current()
			p.advance()
			closeRange := Range{Start: closeStart, End: p.current()}
			body.Range.End = closeRange.End
			return body, closeRange, nil
		}
		if p.peek() == 0 {
			break
		}

		itemStart := p.current()
		name, nameRange, err := p.parseIdent()
		if err != nil {
			return nil, Range{}, err
		}
		p.skipTrivia()

		if p.peek() == '=' {
			equalsStart := p.current()
			p.advance()
			equalsRange := Range{Start: equalsStart, End: p.current()}
			p.skipTrivia()

			if previous, exists := attributes[name]; exists {
				return nil, Range{}, p.errorRange(
					ErrDuplicateAttribute,
					nameRange.Start, nameRange.End,
					"attribute %q is redefined; previous definition at %s",
					name, previous.Start.String(),
				)
			}
			attributes[name] = nameRange

			pathLength := len(p.path)
			p.pushPath(PathSegment{Kind: "attribute", Name: name, Range: nameRange})
			value, err := p.parseExpression()
			p.popPath(pathLength)
			if err != nil {
				return nil, Range{}, err
			}

			attribute := &Attribute{
				Name:        name,
				NameRange:   nameRange,
				EqualsRange: equalsRange,
				Value:       value,
				Range:       Range{Start: itemStart, End: value.SourceRange().End},
			}
			body.Items = append(body.Items, attribute)
			p.skipTrivia()
			if p.peek() == ';' {
				p.advance()
				p.skipTrivia()
			}
			continue
		}

		block := &Block{Type: name, TypeRange: nameRange, Range: Range{Start: itemStart}}
		for {
			p.skipTrivia()
			switch p.peek() {
			case '{':
				openStart := p.current()
				p.advance()
				block.OpenRange = Range{Start: openStart, End: p.current()}

				pathLength := len(p.path)
				p.pushPath(PathSegment{
					Kind:  "block",
					Name:  blockDisplayName(block),
					Range: Range{Start: itemStart, End: block.OpenRange.End},
				})
				nested, closeRange, err := p.parseBody(true, block.OpenRange)
				p.popPath(pathLength)
				if err != nil {
					return nil, Range{}, err
				}
				block.Body = nested
				block.CloseRange = closeRange
				block.Range.End = closeRange.End
				body.Items = append(body.Items, block)

				p.skipTrivia()
				if p.peek() == ';' {
					p.advance()
					p.skipTrivia()
				}
				goto nextBodyItem

			case '"':
				expr, err := p.parseTemplate()
				if err != nil {
					return nil, Range{}, err
				}
				exprRange := expr.SourceRange()
				value, ok := stringLiteralValue(expr)
				if !ok {
					return nil, Range{}, p.errorRange(
						ErrExpectedToken, exprRange.Start, exprRange.End,
						"block labels must not contain interpolations",
					)
				}
				block.Labels = append(block.Labels, Label{
					Value:  value,
					Quoted: true,
					Range:  exprRange,
				})

			default:
				if isIdentStart(p.peek()) {
					label, labelRange, err := p.parseIdent()
					if err != nil {
						return nil, Range{}, err
					}
					block.Labels = append(block.Labels, Label{
						Value:  label,
						Quoted: false,
						Range:  labelRange,
					})
					continue
				}
				at := p.current()
				return nil, Range{}, p.failExpected(at, "a block label or opening brace")
			}
		}

	nextBodyItem:
	}

	body.Range.End = p.current()
	if stopAtBrace && p.atEnd() {
		return nil, Range{}, p.errorRange(
			ErrUnclosedBlock, openRange.Start, p.current(),
			"unclosed block; expected closing brace",
		)
	}
	return body, Range{}, nil
}
