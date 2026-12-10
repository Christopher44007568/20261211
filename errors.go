package hclstream

import (
	"strings"
)

type ErrorKind string

const (
	ErrTruncatedExpression ErrorKind = "truncated_expression"
	ErrUnexpectedToken     ErrorKind = "unexpected_token"
	ErrExpectedToken       ErrorKind = "expected_token"
	ErrUnterminatedString  ErrorKind = "unterminated_string"
	ErrUnterminatedHeredoc ErrorKind = "unterminated_heredoc"
	ErrUnclosedBlock       ErrorKind = "unclosed_block"
	ErrInvalidSyntax       ErrorKind = "invalid_syntax"
	ErrDuplicateAttribute  ErrorKind = "duplicate_attribute"
)

// PathSegment identifies one configuration container crossed while parsing.
type PathSegment struct {
	Kind  string `json:"kind"`
	Name  string `json:"name,omitempty"`
	Range Range  `json:"range"`
}

// ParseError is the canonical error returned by both bulk and chunked parsing.
type ParseError struct {
	Kind     ErrorKind     `json:"kind"`
	Message  string        `json:"message"`
	Range    Range         `json:"range"`
	Path     []PathSegment `json:"path,omitempty"`
	PathText string        `json:"pathText,omitempty"`
}

func (e *ParseError) Error() string {
	var builder strings.Builder
	if e.PathText != "" {
		builder.WriteString(e.PathText)
		builder.WriteString(": ")
	}
	builder.WriteString(string(e.Kind))
	builder.WriteString(": ")
	builder.WriteString(e.Message)
	builder.WriteString(" at ")
	builder.WriteString(e.Range.Start.String())
	if e.Range.End != e.Range.Start {
		builder.WriteString("..")
		builder.WriteString(e.Range.End.String())
	}
	return builder.String()
}

func formatPath(path []PathSegment) string {
	if len(path) == 0 {
		return ""
	}
	parts := make([]string, 0, len(path))
	for _, segment := range path {
		switch segment.Kind {
		case "block":
			parts = append(parts, segment.Name)
		case "attribute":
			parts = append(parts, `attribute "`+segment.Name+`"`)
		case "object_field":
			parts = append(parts, `object field "`+segment.Name+`"`)
		case "list_index":
			parts = append(parts, "list index ["+segment.Name+"]")
		case "argument":
			parts = append(parts, "argument "+segment.Name)
		default:
			if segment.Name == "" {
				parts = append(parts, segment.Kind)
			} else {
				parts = append(parts, segment.Kind+" "+segment.Name)
			}
		}
	}
	return strings.Join(parts, " > ")
}
