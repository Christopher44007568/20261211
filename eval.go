package hclstream

import (
	"fmt"
)

// Resolver evaluates one parsed interpolation expression. The expression
// carries its own absolute source range, so callers can attach evaluation
// errors to the exact interpolation in the source document.
type Resolver func(expression Expression) (any, error)

// TemplateEvalError wraps a resolver failure with the interpolation range.
type TemplateEvalError struct {
	InterpolationRange Range
	ExpressionRange    Range
	Cause              error
}

func (e *TemplateEvalError) Error() string {
	return fmt.Sprintf("template interpolation at %s: %v", e.InterpolationRange.Start, e.Cause)
}

func (e *TemplateEvalError) Unwrap() error {
	return e.Cause
}

// RenderTemplate evaluates text and interpolation parts using resolver.
// Static text is the decoded source text from the parser. Directive parts are
// preserved by the parser but are not executed by this small rendering helper.
func RenderTemplate(template *TemplateExpr, resolve Resolver) (string, error) {
	if template == nil {
		return "", fmt.Errorf("nil template")
	}
	if resolve == nil {
		return "", fmt.Errorf("nil template resolver")
	}

	result := make([]byte, 0, len(template.Range.String()))
	for _, part := range template.Parts {
		switch segment := part.(type) {
		case *TextPart:
			result = append(result, segment.Text...)
		case *InterpolationPart:
			value, err := resolve(segment.Expression)
			if err != nil {
				return "", &TemplateEvalError{
					InterpolationRange: segment.Range,
					ExpressionRange:    segment.Expression.SourceRange(),
					Cause:              err,
				}
			}
			result = append(result, fmt.Sprint(value)...)
		case *DirectivePart:
			return "", fmt.Errorf("template directive at %s is not evaluated by RenderTemplate", segment.Range.Start)
		default:
			return "", fmt.Errorf("unknown template part %T", part)
		}
	}
	return string(result), nil
}
