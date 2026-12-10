package hclstream_test

import (
	"strings"
	"testing"

	"github.com/feedback/hclstream"
)

func TestRichConfigStructureAndPositions(t *testing.T) {
	file := parseOK(t, richConfig)

	if len(file.Comments) < 3 {
		t.Fatalf("expected comments to be retained, got %d: %#v", len(file.Comments), file.Comments)
	}

	var resource *hclstream.Block
	var terraform *hclstream.Block
	var itemsAttr *hclstream.Attribute
	var templateAttr *hclstream.Attribute
	var quotedAttr *hclstream.Attribute
	for _, item := range file.Body.Items {
		switch node := item.(type) {
		case *hclstream.Block:
			if node.Type == "resource" {
				resource = node
			}
			if node.Type == "terraform" {
				terraform = node
			}
		case *hclstream.Attribute:
			switch node.Name {
			case "items":
				itemsAttr = node
			case "template":
				templateAttr = node
			case "quoted":
				quotedAttr = node
			}
		}
	}

	if terraform == nil || len(terraform.Body.Items) != 1 {
		t.Fatalf("terraform block hierarchy missing: %#v", terraform)
	}
	if resource == nil {
		t.Fatal("resource block not found at root")
	}
	if len(resource.Labels) != 2 || resource.Labels[0].Value != "aws_instance" || resource.Labels[1].Value != "web" {
		t.Fatalf("unexpected labels: %#v", resource.Labels)
	}
	if got := resource.TypeRange.Start; got.Line != 9 || got.Column != 1 || got.Offset != strings.Index(richConfig, "resource ") {
		t.Fatalf("resource type position wrong: %+v", got)
	}

	var lifecycle *hclstream.Block
	var tagAttribute *hclstream.Attribute
	for _, item := range resource.Body.Items {
		switch node := item.(type) {
		case *hclstream.Block:
			if node.Type == "lifecycle" {
				lifecycle = node
			}
		case *hclstream.Attribute:
			if node.Name == "tags" {
				tagAttribute = node
			}
		}
	}
	if lifecycle == nil || len(lifecycle.Body.Items) != 1 {
		t.Fatalf("nested lifecycle block hierarchy changed: %#v", lifecycle)
	}
	if lifecycle.TypeRange.Start.Line != 17 || lifecycle.TypeRange.Start.Column != 3 {
		t.Fatalf("lifecycle position wrong: %+v", lifecycle.TypeRange.Start)
	}
	if tagAttribute == nil {
		t.Fatal("tags object attribute missing")
	}
	tags, ok := tagAttribute.Value.(*hclstream.ObjectExpr)
	if !ok || len(tags.Fields) != 2 {
		t.Fatalf("tags is not a two-field object: %#v", tagAttribute.Value)
	}
	ports := tags.Fields[1].Value.(*hclstream.ListExpr)
	if len(ports.Elements) != 2 {
		t.Fatalf("ports list wrong: %#v", ports)
	}

	items, ok := itemsAttr.Value.(*hclstream.ListExpr)
	if !ok || len(items.Elements) != 2 {
		t.Fatalf("object list wrong: %#v", itemsAttr.Value)
	}
	firstObject := items.Elements[0].(*hclstream.ObjectExpr)
	firstName, ok := firstObject.Fields[0].Value.(*hclstream.LiteralExpr)
	if !ok || firstName.Kind != "string" || firstName.Value != "a" {
		t.Fatalf("first object content wrong: %#v", firstObject.Fields[0])
	}

	template := templateAttr.Value.(*hclstream.TemplateExpr)
	if template.Style != "heredoc" || template.Marker != "EOT" || !template.Indented {
		t.Fatalf("heredoc metadata wrong: %#v", template)
	}
	interpolations := make([]*hclstream.InterpolationPart, 0, 2)
	for _, part := range template.Parts {
		if interpolation, ok := part.(*hclstream.InterpolationPart); ok {
			interpolations = append(interpolations, interpolation)
		}
	}
	if len(interpolations) != 2 {
		t.Fatalf("expected two shared-heredoc interpolations, got %d: %#v", len(interpolations), template.Parts)
	}
	if interpolations[0].Range.Start.Offset >= interpolations[1].Range.Start.Offset {
		t.Fatalf("interpolation order/source positions wrong: %+v %+v", interpolations[0].Range, interpolations[1].Range)
	}
	firstIdent := interpolations[0].Expression.(*hclstream.IdentifierExpr)
	if firstIdent.Name != "name" || firstIdent.Range.Start.Line != 28 {
		t.Fatalf("first interpolation expression position wrong: %#v", firstIdent)
	}
	secondCall := interpolations[1].Expression.(*hclstream.CallExpr)
	if secondCall.Name != "foo" || len(secondCall.Args) != 2 {
		t.Fatalf("second interpolation call wrong: %#v", secondCall)
	}
	if secondCall.Range.Start.Line != 29 {
		t.Fatalf("second interpolation must retain independent line position, got %+v", secondCall.Range.Start)
	}

	quoted := quotedAttr.Value.(*hclstream.TemplateExpr)
	if quoted.Style != "quoted" || len(quoted.Parts) != 3 {
		t.Fatalf("quoted template parts wrong: %#v", quoted)
	}
}

func TestTemplateBracesDoNotCloseOuterBlock(t *testing.T) {
	source := `resource "x" "y" {
  quoted = "a ${foo(bar)} ) ]"
  heredoc = <<-EOT
    ${baz(a(b))}
    literal } )
EOT
}
`
	file := parseOK(t, source)
	block := file.Body.Items[0].(*hclstream.Block)
	if block.Type != "resource" || len(block.Body.Items) != 2 {
		t.Fatalf("outer block was closed early: %#v", block)
	}
	heredocAttr := block.Body.Items[1].(*hclstream.Attribute)
	template := heredocAttr.Value.(*hclstream.TemplateExpr)
	if template.Style != "heredoc" || len(template.Parts) < 3 {
		t.Fatalf("heredoc template lost interpolation: %#v", template)
	}
	if block.CloseRange.End.Offset != len(source)-1 {
		t.Fatalf("block close range %+v does not reach final brace", block.CloseRange)
	}

	for _, chunks := range [][][]byte{
		{[]byte(source)},
		byteChunks(source),
		randomChunks(source, 7),
	} {
		parsed, err := hclstream.ParseChunks(chunks)
		if err != nil {
			t.Fatalf("chunked template-block parse failed: %v", err)
		}
		if canonicalJSON(t, parsed) != canonicalJSON(t, file) {
			t.Fatal("chunked template-block tree differs")
		}
	}
}

func TestBlockHierarchyChangesAreNotValueEquivalent(t *testing.T) {
	flat := `resource "a" "b" {
  value = 1
}`
	nested := `resource "a" "b" {
  child {
    value = 1
  }
}`
	flatFile := parseOK(t, flat)
	nestedFile := parseOK(t, nested)
	if canonicalJSON(t, flatFile) == canonicalJSON(t, nestedFile) {
		t.Fatal("block hierarchy change produced identical tree")
	}
	flatBlock := flatFile.Body.Items[0].(*hclstream.Block)
	nestedBlock := nestedFile.Body.Items[0].(*hclstream.Block)
	if len(flatBlock.Body.Items) != 1 {
		t.Fatalf("flat resource should contain one attribute, got %d", len(flatBlock.Body.Items))
	}
	if len(nestedBlock.Body.Items) != 1 {
		t.Fatalf("nested resource should contain one child block, got %d", len(nestedBlock.Body.Items))
	}
	child, ok := nestedBlock.Body.Items[0].(*hclstream.Block)
	if !ok || child.Type != "child" || len(child.Body.Items) != 1 {
		t.Fatalf("moved value did not preserve child hierarchy: %#v", nestedBlock.Body.Items)
	}
}
