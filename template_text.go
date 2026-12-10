package hclstream

import (
	"bytes"
	"fmt"
	"strconv"
	"strings"
	"unicode/utf8"
)

// decodeTemplateText decodes HCL string escape sequences in static template
// text. Template interpolation source is parsed separately and is not passed
// through this decoder.
func decodeTemplateText(raw []byte) (string, error) {
	if !bytes.Contains(raw, []byte{'\\'}) {
		return string(raw), nil
	}
	var builder strings.Builder
	for i := 0; i < len(raw); {
		c := raw[i]
		if c != '\\' {
			builder.WriteByte(c)
			i++
			continue
		}
		i++
		if i >= len(raw) {
			return "", fmt.Errorf("invalid escape at end of string")
		}
		switch raw[i] {
		case 'a':
			builder.WriteByte('\a')
			i++
		case 'b':
			builder.WriteByte('\b')
			i++
		case 'f':
			builder.WriteByte('\f')
			i++
		case 'n':
			builder.WriteByte('\n')
			i++
		case 'r':
			builder.WriteByte('\r')
			i++
		case 't':
			builder.WriteByte('\t')
			i++
		case 'v':
			builder.WriteByte('\v')
			i++
		case '\\':
			builder.WriteByte('\\')
			i++
		case '"':
			builder.WriteByte('"')
			i++
		case '\'':
			builder.WriteByte('\'')
			i++
		case 'x':
			if i+2 >= len(raw) {
				return "", fmt.Errorf("invalid \\x escape")
			}
			value, err := strconv.ParseUint(string(raw[i+1:i+3]), 16, 8)
			if err != nil {
				return "", fmt.Errorf("invalid \\x escape: %w", err)
			}
			builder.WriteRune(rune(value))
			i += 3
		case 'u':
			if i+4 >= len(raw) {
				return "", fmt.Errorf("invalid \\u escape")
			}
			value, err := strconv.ParseUint(string(raw[i+1:i+5]), 16, 32)
			if err != nil {
				return "", fmt.Errorf("invalid \\u escape: %w", err)
			}
			builder.WriteRune(rune(value))
			i += 5
		case 'U':
			if i+8 >= len(raw) {
				return "", fmt.Errorf("invalid \\U escape")
			}
			value, err := strconv.ParseUint(string(raw[i+1:i+9]), 16, 32)
			if err != nil {
				return "", fmt.Errorf("invalid \\U escape: %w", err)
			}
			builder.WriteRune(rune(value))
			i += 9
		default:
			if utf8.RuneLen(rune(raw[i])) > 0 {
				return "", fmt.Errorf("unsupported escape \\%c", raw[i])
			}
			return "", fmt.Errorf("invalid escape byte %#x", raw[i])
		}
	}
	return builder.String(), nil
}

func staticTemplateValue(expr *TemplateExpr) (string, bool) {
	if expr == nil {
		return "", false
	}
	var builder strings.Builder
	for _, part := range expr.Parts {
		switch p := part.(type) {
		case *TextPart:
			builder.WriteString(p.Text)
		default:
			return "", false
		}
	}
	return builder.String(), true
}

func stringLiteralValue(expr Expression) (string, bool) {
	switch value := expr.(type) {
	case *LiteralExpr:
		if value.Kind == "string" {
			text, ok := value.Value.(string)
			return text, ok
		}
	case *TemplateExpr:
		return staticTemplateValue(value)
	}
	return "", false
}
