package hclstream

import (
	"strings"
)

func (p *parser) parseTemplate() (Expression, error) {
	p.skipTrivia()
	if p.peek() == '"' {
		return p.parseQuotedTemplate()
	}
	if p.peek() == '<' && p.peekAt(1) == '<' {
		return p.parseHeredoc()
	}
	return nil, p.failExpected(p.current(), "string or heredoc template")
}

func (p *parser) parseQuotedTemplate() (Expression, error) {
	start := p.current()
	openLocal := p.pos
	if closeLocal, dynamic, ok := scanPlainQuotedString(p.src, openLocal); ok && !dynamic {
		raw := p.src[openLocal+1 : closeLocal]
		decoded, err := decodeTemplateText(raw)
		if err != nil {
			return nil, p.errorRange(ErrInvalidSyntax, start, p.current(), "%v", err)
		}
		for p.pos <= closeLocal {
			p.advance()
		}
		return &LiteralExpr{
			Kind:  "string",
			Value: decoded,
			Range: Range{Start: start, End: p.current()},
		}, nil
	}
	p.advance() // opening quote

	var parts []TemplatePart
	textStart := p.pos
	textStartPos := p.current()

	flushText := func(endLocal int, end Position) error {
		raw := p.src[textStart:endLocal]
		if len(raw) == 0 {
			return nil
		}
		decoded, err := decodeTemplateText(raw)
		if err != nil {
			return p.errorRange(ErrInvalidSyntax, textStartPos, end, "%v", err)
		}
		parts = append(parts, &TextPart{Text: decoded, Range: Range{Start: textStartPos, End: end}})
		return nil
	}

	for !p.atEnd() {
		b := p.peek()
		switch {
		case b == '"':
			end := p.current()
			if err := flushText(p.pos, end); err != nil {
				return nil, err
			}
			p.advance()
			return &TemplateExpr{
				Style: "quoted",
				Parts: parts,
				Range: Range{Start: start, End: p.current()},
			}, nil

		case b == '\\':
			p.advance()
			if !p.atEnd() {
				p.advance()
			}

		case (b == '$' || b == '%') && p.peekAt(1) == '{':
			if err := flushText(p.pos, p.current()); err != nil {
				return nil, err
			}
			openStart := p.current()
			lead := b
			p.advance()
			p.advance()

			if lead == '$' {
				expression, err := p.parseExpression()
				if err != nil {
					return nil, err
				}
				p.skipTrivia()
				if p.peek() != '}' {
					return nil, p.failExpected(p.current(), "closing brace for interpolation")
				}
				p.advance()
				parts = append(parts, &InterpolationPart{
					Expression: expression,
					Range:      Range{Start: openStart, End: p.current()},
				})
			} else {
				directive, err := p.parseDirective(openStart)
				if err != nil {
					return nil, err
				}
				parts = append(parts, directive)
			}

			textStart = p.pos
			textStartPos = p.current()

		default:
			p.advance()
		}
	}

	return nil, p.errorRange(
		ErrUnterminatedString, start, p.current(),
		"unterminated quoted string",
	)
}

// scanPlainQuotedString finds the closing quote of a double-quoted literal and
// reports whether a top-level template introducer is present.
func scanPlainQuotedString(src []byte, open int) (close int, dynamic bool, ok bool) {
	if open >= len(src) || src[open] != '"' {
		return 0, false, false
	}
	i := open + 1
	for i < len(src) {
		switch src[i] {
		case '\\':
			i += 2
		case '"':
			return i, false, true
		case '$', '%':
			if i+1 < len(src) && src[i+1] == '{' {
				return 0, true, true
			}
			i++
		default:
			i++
		}
	}
	return 0, false, false
}

func (p *parser) parseDirective(openStart Position) (*DirectivePart, error) {
	startLocal := p.pos
	endLocal, ok := matchBrace(p.src, p.pos)
	if !ok {
		return nil, p.errorRange(
			ErrUnterminatedString, openStart, p.current(),
			"unterminated template directive",
		)
	}
	raw := string(p.src[startLocal:endLocal])
	for p.pos <= endLocal {
		p.advance()
	}
	return &DirectivePart{
		Raw:   strings.TrimSpace(raw),
		Range: Range{Start: openStart, End: p.current()},
	}, nil
}

func (p *parser) parseHeredoc() (Expression, error) {
	start := p.current()
	p.advance() // first '<'
	p.advance() // second '<'

	indented := false
	if p.peek() == '-' {
		indented = true
		p.advance()
	}

	markerStart := p.current()
	var markerBuilder strings.Builder
	for isMarkerByte(p.peek()) {
		markerBuilder.WriteByte(p.advance())
	}
	marker := markerBuilder.String()
	markerRange := Range{Start: markerStart, End: p.current()}
	if marker == "" {
		return nil, p.failExpected(markerStart, "heredoc marker identifier")
	}

	if p.peek() == '\r' {
		p.advance()
	}
	if p.peek() != '\n' {
		return nil, p.errorRange(ErrInvalidSyntax, markerRange.Start, p.current(), "expected newline after heredoc marker %q", marker)
	}
	p.advance() // header newline

	contentStart := p.pos
	contentStartPos := p.current()
	termLineStart, _, markerEnd, found := findHeredocTerminator(p.src, contentStart, marker, indented)
	if !found {
		return nil, p.errorRange(
			ErrUnterminatedHeredoc, start, p.current(),
			"unterminated heredoc marker %q", marker,
		)
	}

	template := &TemplateExpr{
		Style:    "heredoc",
		Marker:   marker,
		Indented: indented,
		Range:    Range{Start: start},
	}

	var parts []TemplatePart
	textStart := p.pos
	textStartPos := contentStartPos

	flushText := func(endLocal int, end Position) error {
		raw := p.src[textStart:endLocal]
		if len(raw) == 0 {
			return nil
		}
		decoded, err := decodeTemplateText(raw)
		if err != nil {
			return p.errorRange(ErrInvalidSyntax, textStartPos, end, "%v", err)
		}
		parts = append(parts, &TextPart{Text: decoded, Range: Range{Start: textStartPos, End: end}})
		return nil
	}

	contentEnd := termLineStart
	for p.pos < contentEnd {
		b := p.peek()
		switch {
		case b == '\\':
			p.advance()
			if !p.atEnd() {
				p.advance()
			}
		case (b == '$' || b == '%') && p.peekAt(1) == '{':
			if err := flushText(p.pos, p.current()); err != nil {
				return nil, err
			}
			openStart := p.current()
			lead := b
			p.advance()
			p.advance()
			if lead == '$' {
				expression, err := p.parseExpression()
				if err != nil {
					return nil, err
				}
				p.skipTrivia()
				if p.peek() != '}' {
					return nil, p.failExpected(p.current(), "closing brace for heredoc interpolation")
				}
				p.advance()
				parts = append(parts, &InterpolationPart{
					Expression: expression,
					Range:      Range{Start: openStart, End: p.current()},
				})
			} else {
				directive, err := p.parseDirective(openStart)
				if err != nil {
					return nil, err
				}
				parts = append(parts, directive)
			}
			textStart = p.pos
			textStartPos = p.current()
		default:
			p.advance()
		}
	}
	if err := flushText(contentEnd, p.current()); err != nil {
		return nil, err
	}

	for p.pos < markerEnd {
		p.advance()
	}
	template.Parts = parts
	template.Range.End = p.current()
	return template, nil
}

// findHeredocTerminator locates the closing marker line. It returns the start
// of the whole terminator line, the marker start, and the exclusive marker end.
func findHeredocTerminator(src []byte, start int, marker string, indented bool) (lineStart, markerStart, markerEnd int, ok bool) {
	i := start
	for i < len(src) {
		lineStart = i
		j := i
		if indented {
			for j < len(src) && (src[j] == ' ' || src[j] == '\t') {
				j++
			}
		}
		if j+len(marker) <= len(src) && string(src[j:j+len(marker)]) == marker {
			k := j + len(marker)
			for k < len(src) && (src[k] == ' ' || src[k] == '\t' || src[k] == '\r') {
				k++
			}
			if k == len(src) || src[k] == '\n' {
				return lineStart, j, j + len(marker), true
			}
		}
		for i < len(src) && src[i] != '\n' {
			i++
		}
		if i < len(src) {
			i++
		}
	}
	return 0, 0, 0, false
}
