package promql

import "fmt"

// Range is a half-open source span. Start and End count Unicode code points.
// ByteStart and ByteEnd are the corresponding UTF-8 byte offsets.
type Range struct {
	Start     int `json:"start"`
	End       int `json:"end"`
	ByteStart int `json:"byte_start"`
	ByteEnd   int `json:"byte_end"`
	Line      int `json:"line"`
	Column    int `json:"column"`
	EndLine   int `json:"end_line,omitempty"`
	EndColumn int `json:"end_column,omitempty"`
}

func (r Range) String() string {
	return fmt.Sprintf("%d:%d", r.Line, r.Column)
}

type TokenKind string

const (
	TokenIdentifier  TokenKind = "identifier"
	TokenNumber      TokenKind = "number"
	TokenDuration    TokenKind = "duration"
	TokenString      TokenKind = "string"
	TokenOperator    TokenKind = "operator"
	TokenPunctuation TokenKind = "punctuation"
	TokenComment     TokenKind = "comment"
	TokenEOF         TokenKind = "eof"
)

// Token is one lexical marker. Value always contains the exact source text.
type Token struct {
	Kind  TokenKind `json:"kind"`
	Value string    `json:"value"`
	Range Range     `json:"range"`
}

// ParseError is the first error encountered while lexing or parsing.
type ParseError struct {
	Code     string `json:"code"`
	Message  string `json:"message"`
	Position Range  `json:"position"`
}

func (e *ParseError) Error() string {
	return fmt.Sprintf("%s: %s at line %d column %d", e.Code, e.Message, e.Position.Line, e.Position.Column)
}

const (
	CodeEmptyQuery      = "EMPTY_QUERY"
	CodeLexical         = "LEXICAL_ERROR"
	CodeUnexpectedToken = "UNEXPECTED_TOKEN"
	CodeUnclosedParen   = "UNCLOSED_PARENTHESIS"
	CodeUnclosedBracket = "UNCLOSED_BRACKET"
	CodeUnclosedBrace   = "UNCLOSED_BRACE"
	CodeUnclosedString  = "UNCLOSED_STRING"
	CodeUnknownFunction = "UNKNOWN_FUNCTION"
	CodeArgumentCount   = "INVALID_ARGUMENT_COUNT"
	CodeInvalidDuration = "INVALID_DURATION"
	CodeInvalidMatcher  = "INVALID_LABEL_MATCHER"
	CodeInvalidString   = "INVALID_STRING"
	CodeInvalidSyntax   = "INVALID_SYNTAX"
)
