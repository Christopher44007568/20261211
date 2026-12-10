package hclstream

import (
	"bytes"
	"fmt"
	"strconv"
)

var binaryPrecedence = map[string]int{
	"||": 1,
	"&&": 2,
	"==": 3,
	"!=": 3,
	"<":  4,
	"<=": 4,
	">":  4,
	">=": 4,
	"+":  5,
	"-":  5,
	"*":  6,
	"/":  6,
	"%":  6,
}

func (p *parser) parseExpression() (Expression, error) {
	return p.parseConditional()
}

func (p *parser) parseConditional() (Expression, error) {
	condition, err := p.parseBinary(0)
	if err != nil {
		return nil, err
	}
	p.skipTrivia()
	if p.peek() != '?' {
		return condition, nil
	}
	questionStart := p.current()
	p.advance()
	questionRange := Range{Start: questionStart, End: p.current()}
	p.skipTrivia()

	thenValue, err := p.parseExpression()
	if err != nil {
		return nil, err
	}
	p.skipTrivia()
	if p.peek() != ':' {
		return nil, p.failExpected(p.current(), "':' in conditional expression")
	}
	colonStart := p.current()
	p.advance()
	colonRange := Range{Start: colonStart, End: p.current()}
	p.skipTrivia()

	elseValue, err := p.parseExpression()
	if err != nil {
		return nil, err
	}
	return &ConditionalExpr{
		Condition:     condition,
		QuestionRange: questionRange,
		Then:          thenValue,
		ColonRange:    colonRange,
		Else:          elseValue,
		Range:         Range{Start: condition.SourceRange().Start, End: elseValue.SourceRange().End},
	}, nil
}

func (p *parser) parseBinary(minPrecedence int) (Expression, error) {
	left, err := p.parseUnary()
	if err != nil {
		return nil, err
	}

	for {
		p.skipTrivia()
		op, opLength, ok := p.peekBinaryOperator()
		if !ok {
			return left, nil
		}
		precedence := binaryPrecedence[op]
		if precedence < minPrecedence {
			return left, nil
		}

		opStart := p.current()
		for i := 0; i < opLength; i++ {
			p.advance()
		}
		opRange := Range{Start: opStart, End: p.current()}
		p.skipTrivia()

		right, err := p.parseBinary(precedence + 1)
		if err != nil {
			return nil, err
		}
		left = &BinaryExpr{
			Op:      op,
			OpRange: opRange,
			Left:    left,
			Right:   right,
			Range:   Range{Start: left.SourceRange().Start, End: right.SourceRange().End},
		}
	}
}

func (p *parser) peekBinaryOperator() (string, int, bool) {
	if p.atEnd() {
		return "", 0, false
	}
	if p.pos+1 < len(p.src) {
		first, second := p.src[p.pos], p.src[p.pos+1]
		switch {
		case first == '=' && second == '=':
			return "==", 2, true
		case first == '!' && second == '=':
			return "!=", 2, true
		case first == '<' && second == '=':
			return "<=", 2, true
		case first == '>' && second == '=':
			return ">=", 2, true
		case first == '&' && second == '&':
			return "&&", 2, true
		case first == '|' && second == '|':
			return "||", 2, true
		}
	}
	switch p.peek() {
	case '+', '-', '*', '/', '%', '<', '>':
		return string(p.peek()), 1, true
	default:
		return "", 0, false
	}
}

func (p *parser) parseUnary() (Expression, error) {
	p.skipTrivia()
	if p.peek() == '-' || p.peek() == '!' {
		opStart := p.current()
		op := p.advance()
		opRange := Range{Start: opStart, End: p.current()}
		p.skipTrivia()
		operand, err := p.parseUnary()
		if err != nil {
			return nil, err
		}
		return &UnaryExpr{
			Op:      string(op),
			OpRange: opRange,
			Operand: operand,
			Range:   Range{Start: opStart, End: operand.SourceRange().End},
		}, nil
	}
	return p.parsePostfix()
}

func (p *parser) parsePostfix() (Expression, error) {
	expr, err := p.parsePrimary()
	if err != nil {
		return nil, err
	}

	for {
		p.skipTrivia()
		switch p.peek() {
		case '.':
			dotStart := p.current()
			p.advance()
			dotRange := Range{Start: dotStart, End: p.current()}
			p.skipTrivia()
			name, nameRange, err := p.parseIdent()
			if err != nil {
				return nil, err
			}
			expr = &AttrAccessExpr{
				Target:    expr,
				Name:      name,
				NameRange: nameRange,
				Range:     Range{Start: expr.SourceRange().Start, End: nameRange.End},
			}
			_ = dotRange

		case '[':
			openStart := p.current()
			p.advance()
			openRange := Range{Start: openStart, End: p.current()}
			p.skipTrivia()
			index, err := p.parseExpression()
			if err != nil {
				return nil, err
			}
			p.skipTrivia()
			if p.peek() != ']' {
				return nil, p.failExpected(p.current(), "closing bracket ]")
			}
			closeStart := p.current()
			p.advance()
			closeRange := Range{Start: closeStart, End: p.current()}
			expr = &IndexExpr{
				Target:     expr,
				Index:      index,
				OpenRange:  openRange,
				CloseRange: closeRange,
				Range:      Range{Start: expr.SourceRange().Start, End: closeRange.End},
			}

		case '(':
			openStart := p.current()
			p.advance()
			openRange := Range{Start: openStart, End: p.current()}
			args, closeRange, err := p.parseCallArgs()
			if err != nil {
				return nil, err
			}
			call := &CallExpr{
				Callee:          expr,
				Args:            args,
				OpenParenRange:  openRange,
				CloseParenRange: closeRange,
				Range:           Range{Start: expr.SourceRange().Start, End: closeRange.End},
			}
			if ident, ok := expr.(*IdentifierExpr); ok {
				call.Name = ident.Name
				call.NameRange = ident.Range
			}
			expr = call

		default:
			return expr, nil
		}
	}
}

func (p *parser) parseCallArgs() ([]Expression, Range, error) {
	var args []Expression
	p.skipTrivia()
	if p.peek() == ')' {
		closeStart := p.current()
		p.advance()
		return args, Range{Start: closeStart, End: p.current()}, nil
	}

	for index := 0; ; index++ {
		pathLength := len(p.path)
		p.pushPath(PathSegment{Kind: "argument", Name: strconv.Itoa(index)})
		arg, err := p.parseExpression()
		p.popPath(pathLength)
		if err != nil {
			return nil, Range{}, err
		}
		args = append(args, arg)
		p.skipTrivia()

		switch p.peek() {
		case ',':
			p.advance()
			p.skipTrivia()
			if p.peek() == ')' {
				closeStart := p.current()
				p.advance()
				return args, Range{Start: closeStart, End: p.current()}, nil
			}
		case ')':
			closeStart := p.current()
			p.advance()
			return args, Range{Start: closeStart, End: p.current()}, nil
		default:
			return nil, Range{}, p.failExpected(p.current(), "comma or closing parenthesis")
		}
	}
}

func (p *parser) parsePrimary() (Expression, error) {
	p.skipTrivia()
	start := p.current()
	switch {
	case p.atEnd():
		return nil, p.errorAt(ErrTruncatedExpression, start, "unexpected end of expression")
	case p.peek() == '"':
		return p.parseTemplate()
	case p.peek() == '(':
		openStart := p.current()
		p.advance()
		p.skipTrivia()
		inner, err := p.parseExpression()
		if err != nil {
			return nil, err
		}
		p.skipTrivia()
		if p.peek() != ')' {
			return nil, p.failExpected(p.current(), "closing parenthesis )")
		}
		p.advance()
		return &ParenExpr{
			Inner: inner,
			Range: Range{Start: openStart, End: p.current()},
		}, nil
	case p.peek() == '[':
		return p.parseList()
	case p.peek() == '{':
		return p.parseObject()
	case isDigit(p.peek()):
		return p.parseNumber()
	case isIdentStart(p.peek()):
		name, nameRange, err := p.parseIdent()
		if err != nil {
			return nil, err
		}
		switch name {
		case "true":
			return &LiteralExpr{Kind: "bool", Value: true, Range: nameRange}, nil
		case "false":
			return &LiteralExpr{Kind: "bool", Value: false, Range: nameRange}, nil
		case "null":
			return &LiteralExpr{Kind: "null", Value: nil, Range: nameRange}, nil
		default:
			return &IdentifierExpr{Name: name, Range: nameRange}, nil
		}
	case p.peek() == '<' && p.peekAt(1) == '<':
		return p.parseHeredoc()
	default:
		return nil, p.errorAt(
			ErrUnexpectedToken,
			start,
			fmt.Sprintf("unexpected token %q in expression", string(p.peek())),
		)
	}
}

func isDigit(b byte) bool { return b >= '0' && b <= '9' }

func (p *parser) parseNumber() (Expression, error) {
	start := p.current()
	startLocal := p.pos
	sawDecimal := false
	sawExponent := false
	for !p.atEnd() && isDigit(p.peek()) {
		p.advance()
	}
	if p.peek() == '.' && p.peekAt(1) >= '0' && p.peekAt(1) <= '9' {
		sawDecimal = true
		p.advance()
		for !p.atEnd() && isDigit(p.peek()) {
			p.advance()
		}
	}
	if p.peek() == 'e' || p.peek() == 'E' {
		exponentStart := p.pos
		sawExponent = true
		p.advance()
		if p.peek() == '+' || p.peek() == '-' {
			p.advance()
		}
		if !isDigit(p.peek()) {
			return nil, p.errorRange(ErrInvalidSyntax, start, p.current(), "invalid numeric exponent")
		}
		for !p.atEnd() && isDigit(p.peek()) {
			p.advance()
		}
		_ = exponentStart
	}
	end := p.current()
	if !sawDecimal && !sawExponent {
		if integer, ok := parseDecimalIntegerBytes(p.src[startLocal:p.pos]); ok {
			return &LiteralExpr{Kind: "number", Value: integer, Range: Range{Start: start, End: end}}, nil
		}
	}
	raw := string(p.src[startLocal:p.pos])
	if floating, err := strconv.ParseFloat(raw, 64); err == nil {
		return &LiteralExpr{Kind: "number", Value: floating, Range: Range{Start: start, End: end}}, nil
	}
	return &LiteralExpr{Kind: "number", Value: raw, Range: Range{Start: start, End: end}}, nil
}

func parseDecimalIntegerBytes(raw []byte) (int64, bool) {
	var value int64
	for i := 0; i < len(raw); i++ {
		digit := int64(raw[i] - '0')
		if value > (1<<63-1-digit)/10 {
			return 0, false
		}
		value = value*10 + digit
	}
	return value, true
}

func (p *parser) parseList() (Expression, error) {
	openStart := p.current()
	p.advance()
	openRange := Range{Start: openStart, End: p.current()}
	var elements []Expression
	p.skipTrivia()
	if p.peek() == ']' {
		p.advance()
		return &ListExpr{Elements: elements, Range: Range{Start: openStart, End: p.current()}}, nil
	}

	for index := 0; ; index++ {
		pathLength := len(p.path)
		p.pushPath(PathSegment{Kind: "list_index", Name: strconv.Itoa(index), Range: openRange})
		element, err := p.parseExpression()
		p.popPath(pathLength)
		if err != nil {
			return nil, err
		}
		elements = append(elements, element)
		p.skipTrivia()

		switch p.peek() {
		case ']':
			p.advance()
			return &ListExpr{Elements: elements, Range: Range{Start: openStart, End: p.current()}}, nil
		case ',':
			p.advance()
			p.skipTrivia()
			if p.peek() == ']' {
				p.advance()
				return &ListExpr{Elements: elements, Range: Range{Start: openStart, End: p.current()}}, nil
			}
		default:
			if p.atEnd() {
				return nil, p.errorRange(ErrTruncatedExpression, openRange.Start, p.current(), "unterminated list; expected closing bracket")
			}
			return nil, p.failExpected(p.current(), "comma or closing bracket ]")
		}
	}
}

func (p *parser) parseObject() (Expression, error) {
	openStart := p.current()
	p.advance()
	openRange := Range{Start: openStart, End: p.current()}
	var fields []ObjectField
	p.skipTrivia()

	for p.peek() != '}' {
		if p.atEnd() {
			return nil, p.errorRange(ErrUnclosedBlock, openRange.Start, p.current(), "unterminated object; expected closing brace")
		}
		keyStart := p.current()
		key, err := p.parseExpression()
		if err != nil {
			return nil, err
		}
		keyEnd := p.current()
		p.skipTrivia()

		separator := "="
		if p.peek() == '=' || p.peek() == ':' {
			separator = string(p.peek())
			p.advance()
		} else {
			return nil, p.failExpected(p.current(), "=' or ':' after object key")
		}
		p.skipTrivia()

		keyText := objectKeyText(key)
		pathLength := len(p.path)
		p.pushPath(PathSegment{Kind: "object_field", Name: keyText, Range: Range{Start: keyStart, End: keyEnd}})
		value, err := p.parseExpression()
		p.popPath(pathLength)
		if err != nil {
			return nil, err
		}
		fields = append(fields, ObjectField{
			Key:       key,
			KeyText:   keyText,
			Separator: separator,
			Value:     value,
			Range:     Range{Start: keyStart, End: value.SourceRange().End},
		})

		valueEnd := nodeRange(value).End
		valueEndLocal := valueEnd.Offset - p.base.Offset
		sawNewlineAfterValue := bytes.Contains(p.src[valueEndLocal:p.pos], []byte{'\n'})
		crossedNewline := sawNewlineAfterValue || p.skipTrivia()
		switch p.peek() {
		case '}':
			p.advance()
			return &ObjectExpr{Fields: fields, Range: Range{Start: openStart, End: p.current()}}, nil
		case ',':
			p.advance()
			p.skipTrivia()
			if p.peek() == '}' {
				p.advance()
				return &ObjectExpr{Fields: fields, Range: Range{Start: openStart, End: p.current()}}, nil
			}
		default:
			if crossedNewline {
				continue
			}
			if p.atEnd() {
				return nil, p.errorRange(ErrUnclosedBlock, openRange.Start, p.current(), "unterminated object; expected closing brace")
			}
			return nil, p.failExpected(p.current(), "comma, newline, or closing brace }")
		}
	}

	p.advance()
	return &ObjectExpr{Fields: fields, Range: Range{Start: openStart, End: p.current()}}, nil
}

func objectKeyText(key Expression) string {
	switch k := key.(type) {
	case *IdentifierExpr:
		return k.Name
	case *LiteralExpr:
		return fmt.Sprint(k.Value)
	case *TemplateExpr:
		if value, ok := staticTemplateValue(k); ok {
			return value
		}
		return "<template>"
	default:
		return "<expression>"
	}
}
