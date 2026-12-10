package promql

import (
	"fmt"
	"math"
	"strconv"
	"strings"
)

type parserFailure struct {
	err *ParseError
}

type parser struct {
	tokens []Token
	pos    int
	eof    Token
}

// Parse parses a complete PromQL expression. The input may be assembled from
// arbitrary chunks by ParseChunks; buffering the complete expression is
// explicitly supported by the language contract.
func Parse(input string) (result *Result, err error) {
	tokens, lexErr := Tokenize(input)
	if lexErr != nil {
		return &Result{Query: input, Tokens: tokens}, lexErr
	}

	significant := make([]Token, 0, len(tokens))
	for _, token := range tokens {
		if token.Kind != TokenComment {
			significant = append(significant, token)
		}
	}

	p := &parser{tokens: significant, eof: eofToken(input)}
	defer func() {
		if recovered := recover(); recovered != nil {
			if failure, ok := recovered.(parserFailure); ok {
				err = failure.err
				return
			}
			panic(recovered)
		}
	}()

	if len(significant) == 0 {
		return &Result{Query: input, Tokens: tokens}, &ParseError{
			Code:     CodeEmptyQuery,
			Message:  "no expression found in input",
			Position: Range{Line: 1, Column: 1},
		}
	}

	ast := p.parseExpression(0)
	if p.pos < len(p.tokens) {
		token := p.peek()
		p.fail(p.errorAt(token, CodeUnexpectedToken, "unexpected token %q", token.Value))
	}

	if validationErr := validateAST(ast); validationErr != nil {
		return &Result{Query: input, Tokens: tokens, AST: ast}, validationErr
	}

	return &Result{Query: input, Tokens: tokens, AST: ast}, nil
}

// ParseChunks concatenates textual chunks and parses the resulting complete
// expression. Splitting at any Unicode code point or UTF-8 byte boundary does
// not change token ranges, the tree, or the first error.
func ParseChunks(chunks ...string) (*Result, error) {
	return Parse(strings.Join(chunks, ""))
}

// ParseByteChunks concatenates byte chunks and decodes them as UTF-8.
func ParseByteChunks(chunks ...[]byte) (*Result, error) {
	var builder strings.Builder
	for _, chunk := range chunks {
		builder.Write(chunk)
	}
	return Parse(builder.String())
}

func eofToken(input string) Token {
	runeCount := 0
	line := 1
	column := 1
	for _, r := range input {
		runeCount++
		if r == '\n' {
			line++
			column = 1
		} else {
			column++
		}
	}
	end := Range{
		Start:     runeCount,
		End:       runeCount,
		ByteStart: len(input),
		ByteEnd:   len(input),
		Line:      line,
		Column:    column,
		EndLine:   line,
		EndColumn: column,
	}
	return Token{Kind: TokenEOF, Value: "", Range: end}
}

func (p *parser) peek() Token {
	if p.pos < len(p.tokens) {
		return p.tokens[p.pos]
	}
	return p.eof
}

func (p *parser) peekAt(offset int) Token {
	index := p.pos + offset
	if index >= 0 && index < len(p.tokens) {
		return p.tokens[index]
	}
	return p.eof
}

func (p *parser) next() Token {
	token := p.peek()
	if p.pos < len(p.tokens) {
		p.pos++
	}
	return token
}

func (p *parser) atValue(value string) bool {
	return p.peek().Value == value
}

func (p *parser) atKeyword(keyword string) bool {
	token := p.peek()
	return token.Kind == TokenIdentifier && EqualKeyword(token.Value, keyword)
}

func (p *parser) fail(err *ParseError) {
	panic(parserFailure{err: err})
}

func (p *parser) errorAt(token Token, code string, format string, args ...any) *ParseError {
	return &ParseError{Code: code, Message: fmt.Sprintf(format, args...), Position: token.Range}
}

func (p *parser) errorRange(position Range, code string, format string, args ...any) *ParseError {
	return &ParseError{Code: code, Message: fmt.Sprintf(format, args...), Position: position}
}

func (p *parser) expectPunctuation(value string, unclosedCode string) Token {
	token := p.peek()
	if token.Kind == TokenPunctuation && token.Value == value {
		p.next()
		return token
	}
	if token.Kind == TokenEOF {
		p.fail(&ParseError{
			Code:     unclosedCode,
			Message:  fmt.Sprintf("unclosed %q", value),
			Position: token.Range,
		})
	}
	p.fail(p.errorAt(token, CodeUnexpectedToken, "expected %q, found %q", value, token.Value))
	return Token{}
}

func mergeRanges(first, second Range) Range {
	return Range{
		Start:     minInt(first.Start, second.Start),
		End:       maxInt(first.End, second.End),
		ByteStart: minInt(first.ByteStart, second.ByteStart),
		ByteEnd:   maxInt(first.ByteEnd, second.ByteEnd),
		Line:      first.Line,
		Column:    first.Column,
		EndLine:   second.EndLine,
		EndColumn: second.EndColumn,
	}
}

func minInt(a, b int) int {
	if a < b {
		return a
	}
	return b
}

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}

const (
	precedenceOr       = 1
	precedenceAnd      = 2
	precedenceCompare  = 3
	precedenceAdd      = 4
	precedenceMultiply = 5
	precedencePower    = 6
)

func binaryPrecedence(token Token) (int, bool, bool) {
	if token.Kind == TokenIdentifier {
		switch canonicalKeyword(token.Value) {
		case "or":
			return precedenceOr, true, false
		case "and", "unless":
			return precedenceAnd, true, false
		case "atan2", "bitand", "bitor", "bitxor":
			return precedenceMultiply, true, false
		}
	}
	if token.Kind != TokenOperator {
		return 0, false, false
	}
	switch token.Value {
	case "==", "!=", "<=", ">=", "<", ">", "</", ">/":
		return precedenceCompare, true, false
	case "+", "-":
		return precedenceAdd, true, false
	case "*", "/", "%":
		return precedenceMultiply, true, false
	case "^":
		return precedencePower, false, true
	default:
		return 0, false, false
	}
}

func (p *parser) parseExpression(minPrecedence int) Node {
	left := p.parseUnary()
	for {
		token := p.peek()
		precedence, leftAssociative, rightAssociative := binaryPrecedence(token)
		if precedence == 0 || precedence < minPrecedence {
			break
		}
		operator := p.next()
		matching, returnBool := p.parseBinaryModifiers(operator)

		rightMin := precedence + 1
		if rightAssociative {
			rightMin = precedence
		}
		right := p.parseExpression(rightMin)
		left = p.makeBinary(operator, left, right, matching, returnBool)
		_ = leftAssociative
	}
	return left
}

func (p *parser) parseUnary() Node {
	token := p.peek()
	if token.Kind == TokenOperator && (token.Value == "+" || token.Value == "-") {
		operator := p.next()
		operand := p.parseExpression(precedencePower)
		if number, ok := operand.(*NumberExpr); ok {
			if operator.Value == "-" {
				number.Value = -number.Value
				number.Raw = operator.Value + number.Raw
			} else {
				number.Raw = operator.Value + number.Raw
			}
			number.Span = mergeRanges(operator.Range, number.Span)
			return number
		}
		return &UnaryExpr{
			Type:    "unary",
			Op:      operator.Value,
			OpRange: operator.Range,
			Expr:    operand,
			Span:    mergeRanges(operator.Range, operand.SourceRange()),
		}
	}
	return p.parsePrimary()
}

func (p *parser) parsePrimary() Node {
	token := p.peek()
	switch token.Kind {
	case TokenNumber:
		p.next()
		node := p.numberLiteral(token)
		return p.parsePostfix(node)
	case TokenDuration:
		p.next()
		duration := p.durationFromToken(token)
		node := &NumberExpr{
			Type:       "number",
			Value:      float64(duration.Milliseconds) / 1000,
			Raw:        token.Value,
			Duration:   true,
			DurationMS: duration.Milliseconds,
			Span:       token.Range,
		}
		return p.parsePostfix(node)
	case TokenString:
		p.next()
		value, err := decodePromQLString(token.Value)
		if err != nil {
			p.fail(p.errorAt(token, CodeInvalidString, "%s", err.Error()))
		}
		node := &StringExpr{Type: "string", Value: value, Raw: token.Value, Span: token.Range}
		return p.parsePostfix(node)
	case TokenIdentifier:
		lower := canonicalKeyword(token.Value)
		if lower == "inf" || lower == "nan" {
			p.next()
			value := math.Inf(1)
			if lower == "nan" {
				value = math.NaN()
			}
			node := &NumberExpr{Type: "number", Value: value, Raw: token.Value, Span: token.Range}
			return p.parsePostfix(node)
		}
		if spec, ok := aggregateSpecs[lower]; ok && p.aggregateStartsHere() {
			return p.parseAggregate(token, spec)
		}
		if p.peekAt(1).Kind == TokenPunctuation && p.peekAt(1).Value == "(" {
			return p.parseCall(token)
		}
		return p.parseVectorName(token)
	case TokenPunctuation:
		switch token.Value {
		case "(":
			return p.parseParen()
		case "{":
			matchers, span := p.parseMatcherList()
			node := &VectorSelector{Type: "vector_selector", Matchers: matchers, Span: span}
			return p.parsePostfix(node)
		default:
			p.fail(p.errorAt(token, CodeUnexpectedToken, "unexpected punctuation %q", token.Value))
		}
	case TokenEOF:
		p.fail(p.errorAt(p.eof, CodeUnexpectedToken, "unexpected end of input"))
	default:
		p.fail(p.errorAt(token, CodeUnexpectedToken, "unexpected token %q", token.Value))
	}
	return nil
}

func (p *parser) numberLiteral(token Token) *NumberExpr {
	value, err := strconv.ParseFloat(token.Value, 64)
	if err != nil {
		p.fail(p.errorAt(token, CodeInvalidSyntax, "invalid number %q", token.Value))
	}
	return &NumberExpr{Type: "number", Value: value, Raw: token.Value, Span: token.Range}
}

func (p *parser) durationFromToken(token Token) DurationValue {
	switch token.Kind {
	case TokenDuration:
		milliseconds, err := ParseDurationMilliseconds(token.Value)
		if err != nil {
			p.fail(p.errorAt(token, CodeInvalidDuration, "%s", err.Error()))
		}
		return DurationValue{Raw: token.Value, Milliseconds: milliseconds, Range: token.Range}
	case TokenNumber:
		value, err := strconv.ParseFloat(token.Value, 64)
		if err != nil {
			p.fail(p.errorAt(token, CodeInvalidDuration, "invalid duration %q", token.Value))
		}
		return DurationValue{
			Raw:          token.Value,
			Milliseconds: int64(math.Round(value * 1000)),
			Range:        token.Range,
		}
	default:
		p.fail(p.errorAt(token, CodeInvalidDuration, "expected duration or number, found %q", token.Value))
		return DurationValue{}
	}
}

func (p *parser) aggregateStartsHere() bool {
	next := p.peekAt(1)
	if next.Kind == TokenPunctuation && next.Value == "(" {
		return true
	}
	return next.Kind == TokenIdentifier && (EqualKeyword(next.Value, "by") || EqualKeyword(next.Value, "without"))
}

func (p *parser) parseVectorName(name Token) Node {
	p.next()
	selector := &VectorSelector{
		Type:     "vector_selector",
		Name:     name.Value,
		Matchers: []*LabelMatcher{},
		Span:     name.Range,
	}
	if p.atValue("{") {
		matchers, braceSpan := p.parseMatcherList()
		selector.Matchers = matchers
		selector.Span = mergeRanges(name.Range, braceSpan)
	}
	return p.parsePostfix(selector)
}

func (p *parser) parseParen() Node {
	open := p.next()
	if p.peek().Kind == TokenEOF {
		p.fail(&ParseError{Code: CodeUnclosedParen, Message: "unclosed parenthesis", Position: p.eof.Range})
	}
	if p.atValue(")") {
		close := p.next()
		p.fail(p.errorAt(close, CodeUnexpectedToken, "expected expression inside parentheses"))
	}
	inner := p.parseExpression(0)
	close := p.expectPunctuation(")", CodeUnclosedParen)
	return &ParenExpr{Type: "paren", Expr: inner, Span: mergeRanges(open.Range, close.Range)}
}

func (p *parser) parseCall(name Token) Node {
	p.next() // function name
	p.expectPunctuation("(", CodeUnclosedParen)
	args, close := p.parseArgumentList(")")
	call := &CallExpr{
		Type:      "call",
		Name:      name.Value,
		Args:      args,
		NameRange: name.Range,
		Span:      mergeRanges(name.Range, close.Range),
	}
	spec, ok := functionSpecs[name.Value]
	if !ok {
		p.fail(p.errorAt(name, CodeUnknownFunction, "unknown function with name %q", name.Value))
	}
	if len(args) < spec.MinArgs || (spec.MaxArgs >= 0 && len(args) > spec.MaxArgs) {
		p.fail(p.errorRange(call.Span, CodeArgumentCount,
			"function %q expects %s arguments, got %d", name.Value, argumentRangeDescription(spec), len(args)))
	}
	return p.parsePostfix(call)
}

func argumentRangeDescription(spec FunctionSpec) string {
	if spec.MaxArgs < 0 {
		return fmt.Sprintf("at least %d", spec.MinArgs)
	}
	if spec.MinArgs == spec.MaxArgs {
		return strconv.Itoa(spec.MinArgs)
	}
	return fmt.Sprintf("%d to %d", spec.MinArgs, spec.MaxArgs)
}

func (p *parser) parseAggregate(name Token, spec AggregateSpec) Node {
	p.next() // aggregation operator
	var grouping []string
	var ranges []Range
	without := false
	var modifierSpan *Range

	if p.atKeyword("by") || p.atKeyword("without") {
		modifier := p.next()
		without = EqualKeyword(modifier.Value, "without")
		var groupSpan Range
		grouping, ranges, groupSpan = p.parseGroupingList()
		span := mergeRanges(modifier.Range, groupSpan)
		modifierSpan = &span
	}

	p.expectPunctuation("(", CodeUnclosedParen)
	args, close := p.parseArgumentList(")")

	if modifierSpan == nil && (p.atKeyword("by") || p.atKeyword("without")) {
		modifier := p.next()
		without = EqualKeyword(modifier.Value, "without")
		var groupSpan Range
		grouping, ranges, groupSpan = p.parseGroupingList()
		span := mergeRanges(modifier.Range, groupSpan)
		modifierSpan = &span
	}

	if len(args) < spec.MinArgs || len(args) > spec.MaxArgs {
		p.fail(p.errorAt(name, CodeArgumentCount,
			"aggregation %q expects %d arguments, got %d", name.Value, spec.MinArgs, len(args)))
	}

	agg := &AggregateExpr{
		Type:           "aggregate",
		Op:             name.Value,
		OpRange:        name.Range,
		Grouping:       grouping,
		GroupingRanges: ranges,
		Without:        without,
		ModifierRange:  modifierSpan,
		Span:           mergeRanges(name.Range, close.Range),
	}
	if modifierSpan != nil {
		agg.Span = mergeRanges(agg.Span, *modifierSpan)
	}
	if spec.HasParam {
		agg.Param = args[0]
		agg.Expr = args[1]
	} else {
		agg.Expr = args[0]
	}
	return p.parsePostfix(agg)
}

func (p *parser) parseArgumentList(closeValue string) ([]Node, Token) {
	var args []Node
	if p.atValue(closeValue) {
		close := p.next()
		return args, close
	}
	if p.peek().Kind == TokenEOF {
		code := CodeUnclosedParen
		if closeValue == "]" {
			code = CodeUnclosedBracket
		} else if closeValue == "}" {
			code = CodeUnclosedBrace
		}
		p.fail(&ParseError{Code: code, Message: fmt.Sprintf("unclosed %q", closeValue), Position: p.eof.Range})
	}
	for {
		args = append(args, p.parseExpression(0))
		if p.atValue(",") {
			comma := p.next()
			if p.atValue(closeValue) {
				p.fail(p.errorAt(comma, CodeInvalidSyntax, "trailing commas are not allowed in function call arguments"))
			}
			continue
		}
		if p.atValue(closeValue) {
			return args, p.next()
		}
		token := p.peek()
		if token.Kind == TokenEOF {
			code := CodeUnclosedParen
			if closeValue == "]" {
				code = CodeUnclosedBracket
			} else if closeValue == "}" {
				code = CodeUnclosedBrace
			}
			p.fail(&ParseError{Code: code, Message: fmt.Sprintf("unclosed %q", closeValue), Position: token.Range})
		}
		p.fail(p.errorAt(token, CodeUnexpectedToken, "expected %q or comma, found %q", closeValue, token.Value))
		return nil, Token{}
	}
}

func (p *parser) parseGroupingList() ([]string, []Range, Range) {
	open := p.expectPunctuation("(", CodeUnclosedParen)
	var names []string
	var ranges []Range
	if p.atValue(")") {
		p.next()
		close := p.eof
		if p.pos > 0 {
			close = p.tokens[p.pos-1]
		}
		return names, ranges, mergeRanges(open.Range, close.Range)
	}
	if p.peek().Kind == TokenEOF {
		p.fail(&ParseError{Code: CodeUnclosedParen, Message: "unclosed grouping parenthesis", Position: p.eof.Range})
	}
	for {
		nameToken := p.peek()
		if nameToken.Kind != TokenIdentifier && nameToken.Kind != TokenString {
			p.fail(p.errorAt(nameToken, CodeUnexpectedToken, "expected grouping label name"))
		}
		p.next()
		name := nameToken.Value
		if nameToken.Kind == TokenString {
			decoded, err := decodePromQLString(nameToken.Value)
			if err != nil {
				p.fail(p.errorAt(nameToken, CodeInvalidString, "%s", err.Error()))
			}
			name = decoded
		}
		names = append(names, name)
		ranges = append(ranges, nameToken.Range)

		if p.atValue(",") {
			p.next()
			if p.atValue(")") {
				close := p.next()
				return names, ranges, mergeRanges(open.Range, close.Range)
			}
			continue
		}
		if p.atValue(")") {
			close := p.next()
			return names, ranges, mergeRanges(open.Range, close.Range)
		}
		token := p.peek()
		if token.Kind == TokenEOF {
			p.fail(&ParseError{Code: CodeUnclosedParen, Message: "unclosed grouping parenthesis", Position: token.Range})
		}
		p.fail(p.errorAt(token, CodeUnexpectedToken, "expected comma or closing parenthesis, found %q", token.Value))
	}
}

func (p *parser) parseMatcherList() ([]*LabelMatcher, Range) {
	open := p.expectPunctuation("{", CodeUnclosedBrace)
	matchers := []*LabelMatcher{}
	if p.atValue("}") {
		close := p.next()
		return matchers, mergeRanges(open.Range, close.Range)
	}
	if p.peek().Kind == TokenEOF {
		p.fail(&ParseError{Code: CodeUnclosedBrace, Message: "unclosed label matcher brace", Position: p.eof.Range})
	}
	for {
		matchers = append(matchers, p.parseMatcher())
		if p.atValue(",") {
			p.next()
			if p.atValue("}") {
				close := p.next()
				return matchers, mergeRanges(open.Range, close.Range)
			}
			continue
		}
		if p.atValue("}") {
			close := p.next()
			return matchers, mergeRanges(open.Range, close.Range)
		}
		token := p.peek()
		if token.Kind == TokenEOF {
			p.fail(&ParseError{Code: CodeUnclosedBrace, Message: "unclosed label matcher brace", Position: token.Range})
		}
		p.fail(p.errorAt(token, CodeUnexpectedToken, "expected comma or closing brace, found %q", token.Value))
	}
}

func (p *parser) parseMatcher() *LabelMatcher {
	nameToken := p.peek()
	if nameToken.Kind != TokenIdentifier && nameToken.Kind != TokenString {
		p.fail(p.errorAt(nameToken, CodeInvalidMatcher, "expected label name"))
	}
	p.next()

	if nameToken.Kind == TokenString && !p.isMatcherOperator(p.peek()) {
		value, err := decodePromQLString(nameToken.Value)
		if err != nil {
			p.fail(p.errorAt(nameToken, CodeInvalidString, "%s", err.Error()))
		}
		return &LabelMatcher{
			Type:       "label_matcher",
			Name:       "__name__",
			Operator:   "=",
			Value:      value,
			BareMetric: true,
			NameRange:  nameToken.Range,
			ValueRange: nameToken.Range,
			Span:       nameToken.Range,
		}
	}

	operatorToken := p.peek()
	if !p.isMatcherOperator(operatorToken) {
		p.fail(p.errorAt(operatorToken, CodeInvalidMatcher, "expected label matcher operator, found %q", operatorToken.Value))
	}
	p.next()

	valueToken := p.peek()
	if valueToken.Kind != TokenString {
		p.fail(p.errorAt(valueToken, CodeInvalidMatcher, "expected quoted label value"))
	}
	p.next()
	value, err := decodePromQLString(valueToken.Value)
	if err != nil {
		p.fail(p.errorAt(valueToken, CodeInvalidString, "%s", err.Error()))
	}
	if operatorToken.Value == "=~" || operatorToken.Value == "!~" {
		if err := validateRegexp(value); err != nil {
			p.fail(p.errorAt(valueToken, CodeInvalidMatcher, "invalid regular expression %q: %v", value, err))
		}
	}

	name := nameToken.Value
	if nameToken.Kind == TokenString {
		decoded, decodeErr := decodePromQLString(nameToken.Value)
		if decodeErr != nil {
			p.fail(p.errorAt(nameToken, CodeInvalidString, "%s", decodeErr.Error()))
		}
		name = decoded
	}

	return &LabelMatcher{
		Type:          "label_matcher",
		Name:          name,
		Operator:      operatorToken.Value,
		Value:         value,
		NameRange:     nameToken.Range,
		OperatorRange: operatorToken.Range,
		ValueRange:    valueToken.Range,
		Span:          mergeRanges(nameToken.Range, valueToken.Range),
	}
}

func (p *parser) isMatcherOperator(token Token) bool {
	return token.Kind == TokenOperator && (token.Value == "=" || token.Value == "!=" || token.Value == "=~" || token.Value == "!~")
}

func (p *parser) parseBinaryModifiers(operator Token) (*VectorMatching, bool) {
	matching := &VectorMatching{Card: "one-to-one", Labels: []string{}, Span: operator.Range}
	returnBool := false

	if p.atKeyword("bool") {
		boolToken := p.next()
		returnBool = true
		matching.Span = mergeRanges(matching.Span, boolToken.Range)
	}

	if p.atKeyword("on") || p.atKeyword("ignoring") {
		keyword := p.next()
		matching.On = EqualKeyword(keyword.Value, "on")
		labels, ranges, groupSpan := p.parseGroupingList()
		matching.Labels = labels
		matching.LabelRanges = ranges
		matching.Span = mergeRanges(matching.Span, mergeRanges(keyword.Range, groupSpan))
	}

	if p.atKeyword("group_left") || p.atKeyword("group_right") {
		keyword := p.next()
		if EqualKeyword(keyword.Value, "group_left") {
			matching.GroupCard = "many-to-one"
			matching.Card = "many-to-one"
		} else {
			matching.GroupCard = "one-to-many"
			matching.Card = "one-to-many"
		}
		if p.atValue("(") {
			labels, ranges, groupSpan := p.parseGroupingList()
			matching.Include = labels
			matching.IncludeRanges = ranges
			matching.Span = mergeRanges(matching.Span, groupSpan)
		}
		matching.Span = mergeRanges(keyword.Range, matching.Span)
	}

	return matching, returnBool
}

func (p *parser) makeBinary(operator Token, left, right Node, matching *VectorMatching, returnBool bool) Node {
	if canonicalKeyword(operator.Value) == "and" || canonicalKeyword(operator.Value) == "or" || canonicalKeyword(operator.Value) == "unless" {
		if matching.Card == "one-to-one" && matching.GroupCard == "" {
			matching.Card = "many-to-many"
		}
	}
	return &BinaryExpr{
		Type:       "binary",
		Op:         operator.Value,
		OpRange:    operator.Range,
		LHS:        left,
		RHS:        right,
		ReturnBool: returnBool,
		Matching:   matching,
		Span:       mergeRanges(left.SourceRange(), right.SourceRange()),
	}
}

func (p *parser) parsePostfix(node Node) Node {
	for {
		token := p.peek()
		if token.Kind == TokenPunctuation && token.Value == "[" {
			node = p.parseRangeOrSubquery(node)
			continue
		}
		if token.Kind == TokenIdentifier && EqualKeyword(token.Value, "offset") {
			node = p.parseOffset(node, token)
			continue
		}
		if token.Kind == TokenOperator && token.Value == "@" {
			node = p.parseAt(node, token)
			continue
		}
		break
	}
	return node
}

func (p *parser) parseRangeOrSubquery(selector Node) Node {
	open := p.next()
	durationToken := p.peek()
	if durationToken.Kind != TokenDuration && durationToken.Kind != TokenNumber {
		p.fail(p.errorAt(durationToken, CodeInvalidDuration, "expected duration in range selector"))
	}
	duration := p.durationFromToken(durationToken)
	p.next()
	if duration.Milliseconds <= 0 {
		p.fail(p.errorAt(durationToken, CodeInvalidDuration, "range duration must be at least 1 millisecond"))
	}

	if p.atValue(":") {
		p.next()
		var step *DurationValue
		if !p.atValue("]") {
			stepToken := p.peek()
			if stepToken.Kind != TokenDuration && stepToken.Kind != TokenNumber {
				p.fail(p.errorAt(stepToken, CodeInvalidDuration, "expected subquery step duration"))
			}
			stepDuration := p.durationFromToken(stepToken)
			p.next()
			if stepDuration.Milliseconds <= 0 {
				p.fail(p.errorAt(stepToken, CodeInvalidDuration, "subquery step must be at least 1 millisecond"))
			}
			step = &stepDuration
		}
		close := p.expectPunctuation("]", CodeUnclosedBracket)
		return &SubqueryExpr{
			Type:     "subquery",
			Selector: selector,
			Duration: duration,
			Step:     step,
			Span:     mergeRanges(selector.SourceRange(), mergeRanges(open.Range, close.Range)),
		}
	}

	close := p.expectPunctuation("]", CodeUnclosedBracket)
	return &RangeSelector{
		Type:     "range_selector",
		Selector: selector,
		Duration: duration,
		Span:     mergeRanges(selector.SourceRange(), mergeRanges(open.Range, close.Range)),
	}
}

func (p *parser) parseOffset(node Node, keyword Token) Node {
	p.next()
	durationToken := p.peek()
	if durationToken.Kind != TokenDuration && durationToken.Kind != TokenNumber {
		p.fail(p.errorAt(durationToken, CodeInvalidDuration, "expected duration after offset"))
	}
	duration := p.durationFromToken(durationToken)
	p.next()
	modifier := &OffsetModifier{Type: "offset", Duration: duration, Range: mergeRanges(keyword.Range, duration.Range)}
	p.attachOffset(node, modifier)
	extendNodeSpan(node, modifier.Range)
	return node
}

func (p *parser) attachOffset(node Node, modifier *OffsetModifier) {
	switch target := node.(type) {
	case *VectorSelector:
		if target.Offset != nil {
			p.fail(p.errorRange(modifier.Range, CodeInvalidSyntax, "offset may not be set multiple times"))
		}
		target.Offset = modifier
	case *RangeSelector:
		if target.Offset != nil {
			p.fail(p.errorRange(modifier.Range, CodeInvalidSyntax, "offset may not be set multiple times"))
		}
		target.Offset = modifier
	case *SubqueryExpr:
		if target.Offset != nil {
			p.fail(p.errorRange(modifier.Range, CodeInvalidSyntax, "offset may not be set multiple times"))
		}
		target.Offset = modifier
	default:
		p.fail(p.errorRange(modifier.Range, CodeInvalidSyntax, "offset modifier must follow a vector, range vector, or subquery selector"))
	}
}

func (p *parser) parseAt(node Node, atToken Token) Node {
	p.next()
	if p.atKeyword("start") || p.atKeyword("end") {
		functionToken := p.next()
		p.expectPunctuation("(", CodeUnclosedParen)
		close := p.expectPunctuation(")", CodeUnclosedParen)
		modifier := &AtModifier{
			Type:     "at",
			Function: canonicalKeyword(functionToken.Value),
			Range:    mergeRanges(atToken.Range, close.Range),
		}
		p.attachAt(node, modifier)
		extendNodeSpan(node, modifier.Range)
		return node
	}

	sign := 1.0
	if p.peek().Kind == TokenOperator && (p.atValue("+") || p.atValue("-")) {
		signToken := p.next()
		if signToken.Value == "-" {
			sign = -1
		}
	}
	timestampToken := p.peek()
	if timestampToken.Kind != TokenNumber {
		p.fail(p.errorAt(timestampToken, CodeInvalidSyntax, "expected timestamp or start()/end() after @"))
	}
	p.next()
	value, err := strconv.ParseFloat(timestampToken.Value, 64)
	if err != nil || math.IsNaN(value) || math.IsInf(value, 0) {
		p.fail(p.errorAt(timestampToken, CodeInvalidSyntax, "invalid @ timestamp"))
	}
	timestamp := sign * value
	modifier := &AtModifier{Type: "at", Timestamp: &timestamp, Range: mergeRanges(atToken.Range, timestampToken.Range)}
	p.attachAt(node, modifier)
	extendNodeSpan(node, modifier.Range)
	return node
}

func extendNodeSpan(node Node, extra Range) {
	switch target := node.(type) {
	case *VectorSelector:
		target.Span = mergeRanges(target.Span, extra)
	case *RangeSelector:
		target.Span = mergeRanges(target.Span, extra)
	case *SubqueryExpr:
		target.Span = mergeRanges(target.Span, extra)
	}
}

func (p *parser) attachAt(node Node, modifier *AtModifier) {
	switch target := node.(type) {
	case *VectorSelector:
		if target.At != nil {
			p.fail(p.errorRange(modifier.Range, CodeInvalidSyntax, "@ modifier may not be set multiple times"))
		}
		target.At = modifier
	case *RangeSelector:
		if target.At != nil {
			p.fail(p.errorRange(modifier.Range, CodeInvalidSyntax, "@ modifier may not be set multiple times"))
		}
		target.At = modifier
	case *SubqueryExpr:
		if target.At != nil {
			p.fail(p.errorRange(modifier.Range, CodeInvalidSyntax, "@ modifier may not be set multiple times"))
		}
		target.At = modifier
	default:
		p.fail(p.errorRange(modifier.Range, CodeInvalidSyntax, "@ modifier must follow a vector, range vector, or subquery selector"))
	}
}
