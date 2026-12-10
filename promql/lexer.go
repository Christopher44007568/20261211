package promql

import (
	"fmt"
	"strings"
	"unicode"
	"unicode/utf8"
)

type sourceMark struct {
	bytePos int
	runePos int
	line    int
	column  int
}

type lexer struct {
	src          string
	byteAt       int
	runeAt       int
	line         int
	column       int
	tokens       []Token
	bracketDepth int
}

// Tokenize performs one complete lexical scan. It returns all markers before
// the first lexical error together with that error.
func Tokenize(src string) ([]Token, *ParseError) {
	l := &lexer{src: src, line: 1, column: 1}
	for l.byteAt < len(src) {
		start := l.mark()
		r := l.advance()

		switch {
		case isPromSpace(r):
			continue
		case r == '#':
			l.scanLineComment(start)
		case r == '"' || r == '\'':
			if err := l.scanQuotedString(start, r, false); err != nil {
				return l.tokens, err
			}
		case r == '`':
			if err := l.scanQuotedString(start, r, true); err != nil {
				return l.tokens, err
			}
		case isASCIIDigit(r) || (r == '.' && l.peekRune() == '0') || (r == '.' && isASCIIDigit(l.peekRune())):
			l.scanNumberOrDuration(start, r)
		case r == ':' && l.bracketDepth > 0:
			l.emit(start, TokenPunctuation, ":")
		case isNameStart(r) || r == ':':
			l.scanIdentifier(start)
		case isOperatorStart(r):
			l.scanOperator(start, r)
		case isPunctuation(r):
			l.emit(start, TokenPunctuation, string(r))
			switch r {
			case '[':
				l.bracketDepth++
			case ']':
				if l.bracketDepth > 0 {
					l.bracketDepth--
				}
			}
		default:
			return l.tokens, l.errorf(start, CodeLexical, "unexpected character %q", r)
		}
	}
	return l.tokens, nil
}

func (l *lexer) mark() sourceMark {
	return sourceMark{bytePos: l.byteAt, runePos: l.runeAt, line: l.line, column: l.column}
}

func (l *lexer) rangeFrom(start sourceMark) Range {
	return Range{
		Start:     start.runePos,
		End:       l.runeAt,
		ByteStart: start.bytePos,
		ByteEnd:   l.byteAt,
		Line:      start.line,
		Column:    start.column,
		EndLine:   l.line,
		EndColumn: l.column,
	}
}

func (l *lexer) openingRange(start sourceMark, quote rune) Range {
	size := utf8.RuneLen(quote)
	if size < 0 {
		size = 1
	}
	return Range{
		Start:     start.runePos,
		End:       start.runePos + 1,
		ByteStart: start.bytePos,
		ByteEnd:   start.bytePos + size,
		Line:      start.line,
		Column:    start.column,
		EndLine:   start.line,
		EndColumn: start.column + 1,
	}
}

func (l *lexer) emit(start sourceMark, kind TokenKind, value string) {
	l.tokens = append(l.tokens, Token{Kind: kind, Value: value, Range: l.rangeFrom(start)})
}

func (l *lexer) errorf(start sourceMark, code string, format string, args ...any) *ParseError {
	return &ParseError{
		Code:     code,
		Message:  fmt.Sprintf(format, args...),
		Position: l.rangeFrom(start),
	}
}

func (l *lexer) openingError(start sourceMark, quote rune, code string, format string, args ...any) *ParseError {
	return &ParseError{
		Code:     code,
		Message:  fmt.Sprintf(format, args...),
		Position: l.openingRange(start, quote),
	}
}

func (l *lexer) advance() rune {
	if l.byteAt >= len(l.src) {
		return utf8.RuneError
	}
	r, size := utf8.DecodeRuneInString(l.src[l.byteAt:])
	l.byteAt += size
	l.runeAt++
	if r == '\n' {
		l.line++
		l.column = 1
	} else {
		l.column++
	}
	return r
}

func (l *lexer) peekRune() rune {
	if l.byteAt >= len(l.src) {
		return 0
	}
	r, _ := utf8.DecodeRuneInString(l.src[l.byteAt:])
	return r
}

func (l *lexer) peekBytes(prefix string) bool {
	return strings.HasPrefix(l.src[l.byteAt:], prefix)
}

func (l *lexer) scanLineComment(start sourceMark) {
	for l.byteAt < len(l.src) && l.peekRune() != '\n' {
		l.advance()
	}
	l.emit(start, TokenComment, l.src[start.bytePos:l.byteAt])
}

func (l *lexer) scanQuotedString(start sourceMark, quote rune, raw bool) *ParseError {
	for {
		if l.byteAt >= len(l.src) {
			code := CodeUnclosedString
			message := "unterminated quoted string"
			if raw {
				message = "unterminated raw string"
			}
			return l.openingError(start, quote, code, "%s", message)
		}
		r := l.advance()
		if !raw && r == '\n' {
			return l.openingError(start, quote, CodeUnclosedString, "unterminated quoted string")
		}
		if !raw && r == '\\' {
			// Consume the escaped character so an escaped quote does not close
			// the literal. Escape validation happens when the value is decoded.
			if l.byteAt < len(l.src) {
				l.advance()
			}
			continue
		}
		if r == quote {
			l.emit(start, TokenString, l.src[start.bytePos:l.byteAt])
			return nil
		}
	}
}

func (l *lexer) scanIdentifier(start sourceMark) {
	for l.byteAt < len(l.src) && isNameContinue(l.peekRune()) {
		l.advance()
	}
	l.emit(start, TokenIdentifier, l.src[start.bytePos:l.byteAt])
}

func (l *lexer) scanOperator(start sourceMark, first rune) {
	switch first {
	case '=':
		if l.peekRune() == '=' {
			l.advance()
			l.emit(start, TokenOperator, "==")
		} else if l.peekRune() == '~' {
			l.advance()
			l.emit(start, TokenOperator, "=~")
		} else {
			l.emit(start, TokenOperator, "=")
		}
	case '!':
		if l.peekBytes("=") {
			l.advance()
			l.emit(start, TokenOperator, "!=")
		} else if l.peekBytes("~") {
			l.advance()
			l.emit(start, TokenOperator, "!~")
		} else {
			l.emit(start, TokenOperator, "!")
		}
	case '<':
		switch {
		case l.peekBytes("="):
			l.advance()
			l.emit(start, TokenOperator, "<=")
		case l.peekBytes("/"):
			l.advance()
			l.emit(start, TokenOperator, "</")
		default:
			l.emit(start, TokenOperator, "<")
		}
	case '>':
		switch {
		case l.peekBytes("="):
			l.advance()
			l.emit(start, TokenOperator, ">=")
		case l.peekBytes("/"):
			l.advance()
			l.emit(start, TokenOperator, ">/")
		default:
			l.emit(start, TokenOperator, ">")
		}
	default:
		l.emit(start, TokenOperator, string(first))
	}
}

func (l *lexer) scanNumberOrDuration(start sourceMark, first rune) {
	if first == '.' {
		l.consumeASCIIDigits()
	} else {
		l.consumeASCIIDigits()
	}

	// Fractional part. A dot followed by a digit is consumed as a number.
	if l.peekRune() == '.' {
		saved := l.byteAt
		l.advance()
		if isASCIIDigit(l.peekRune()) {
			l.consumeASCIIDigits()
		} else {
			// Trailing dot is accepted by the numeric scanner as part of a
			// number such as "1.".
			_ = saved
		}
	}

	// Exponent part.
	if r := l.peekRune(); r == 'e' || r == 'E' {
		l.advance()
		if r2 := l.peekRune(); r2 == '+' || r2 == '-' {
			l.advance()
		}
		l.consumeASCIIDigits()
	}

	numberEnd := l.byteAt
	durationUnits := 0
	for {
		unit, size := l.peekDurationUnit()
		if unit == "" {
			break
		}
		for i := 0; i < size; i++ {
			l.advance()
		}
		durationUnits++
		if isASCIIDigit(l.peekRune()) {
			l.consumeASCIIDigits()
			continue
		}
		break
	}

	raw := l.src[start.bytePos:l.byteAt]
	if durationUnits > 0 {
		l.emit(start, TokenDuration, raw)
		return
	}
	_ = numberEnd
	l.emit(start, TokenNumber, raw)
}

func (l *lexer) consumeASCIIDigits() {
	for isASCIIDigit(l.peekRune()) {
		l.advance()
	}
}

func (l *lexer) peekDurationUnit() (string, int) {
	if l.peekBytes("ms") {
		return "ms", 2
	}
	switch r := l.peekRune(); r {
	case 's', 'm', 'h', 'd', 'w', 'y':
		return string(r), 1
	default:
		return "", 0
	}
}

func isPromSpace(r rune) bool {
	return r == ' ' || r == '\t' || r == '\n' || r == '\r'
}

func isASCIIDigit(r rune) bool {
	return r >= '0' && r <= '9'
}

func isASCIILetter(r rune) bool {
	return (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z')
}

func isNameStart(r rune) bool {
	return r == '_' || isASCIILetter(r) || (r >= utf8.RuneSelf && unicode.IsLetter(r))
}

func isNameContinue(r rune) bool {
	return isNameStart(r) || isASCIIDigit(r) || r == '.'
}

func isOperatorStart(r rune) bool {
	switch r {
	case '+', '-', '*', '/', '%', '^', '@', '=', '!', '<', '>':
		return true
	default:
		return false
	}
}

func isPunctuation(r rune) bool {
	switch r {
	case '(', ')', '{', '}', '[', ']', ',', ':', ';':
		return true
	default:
		return false
	}
}

// EqualKeyword performs the ASCII case folding used by PromQL's contextual
// keywords. Function and label names never pass through this comparison.
func EqualKeyword(value, keyword string) bool {
	if len(value) != len(keyword) {
		return false
	}
	for i := 0; i < len(value); i++ {
		a := value[i]
		b := keyword[i]
		if a >= 'A' && a <= 'Z' {
			a += 'a' - 'A'
		}
		if a != b {
			return false
		}
	}
	return true
}

func IsKeywordWord(value string, keywords ...string) bool {
	for _, keyword := range keywords {
		if EqualKeyword(value, keyword) {
			return true
		}
	}
	return false
}
