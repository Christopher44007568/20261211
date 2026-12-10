package hclstream_test

import (
	"errors"
	"testing"

	"github.com/feedback/hclstream"
)

func TestSharedHeredocInterpolationsKeepIndependentEvalPositions(t *testing.T) {
	source := `doc = <<EOT
first ${a}
second ${b}
EOT
`
	file := parseOK(t, source)
	attribute := file.Body.Items[0].(*hclstream.Attribute)
	template := attribute.Value.(*hclstream.TemplateExpr)

	var interpolations []*hclstream.InterpolationPart
	for _, part := range template.Parts {
		if interpolation, ok := part.(*hclstream.InterpolationPart); ok {
			interpolations = append(interpolations, interpolation)
		}
	}
	if len(interpolations) != 2 {
		t.Fatalf("expected two interpolations, got %d", len(interpolations))
	}
	if interpolations[0].Range.Start.Line != 2 || interpolations[1].Range.Start.Line != 3 {
		t.Fatalf("unexpected interpolation lines: %+v %+v", interpolations[0].Range.Start, interpolations[1].Range.Start)
	}

	values := map[string]any{"a": "A", "b": "B"}
	resolve := func(expression hclstream.Expression) (any, error) {
		identifier := expression.(*hclstream.IdentifierExpr)
		return values[identifier.Name], nil
	}
	rendered, err := hclstream.RenderTemplate(template, resolve)
	if err != nil {
		t.Fatalf("RenderTemplate: %v", err)
	}
	if want := "first A\nsecond B\n"; rendered != want {
		t.Fatalf("rendered template=%q want %q", rendered, want)
	}

	for _, failing := range []string{"b", "a"} {
		failingName := failing
		failingResolve := func(expression hclstream.Expression) (any, error) {
			identifier := expression.(*hclstream.IdentifierExpr)
			if identifier.Name == failingName {
				return nil, errors.New("missing " + failingName)
			}
			return values[identifier.Name], nil
		}
		_, err := hclstream.RenderTemplate(template, failingResolve)
		var evalErr *hclstream.TemplateEvalError
		if !errors.As(err, &evalErr) {
			t.Fatalf("expected TemplateEvalError for %s, got %v", failingName, err)
		}
		expected := interpolations[0]
		if failingName == "b" {
			expected = interpolations[1]
		}
		if evalErr.InterpolationRange != expected.Range {
			t.Fatalf("evaluation error position for %s=%+v want %+v", failingName, evalErr.InterpolationRange, expected.Range)
		}
		if evalErr.ExpressionRange.Start.Offset != expected.Expression.SourceRange().Start.Offset {
			t.Fatalf("expression range not preserved for %s", failingName)
		}
	}
}
