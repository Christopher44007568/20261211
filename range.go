package hclstream

func nodeRange(node Node) Range {
	if ranged, ok := node.(interface{ SourceRange() Range }); ok {
		return ranged.SourceRange()
	}
	return Range{}
}

func (e *LiteralExpr) SourceRange() Range     { return e.Range }
func (e *IdentifierExpr) SourceRange() Range  { return e.Range }
func (e *TemplateExpr) SourceRange() Range    { return e.Range }
func (e *UnaryExpr) SourceRange() Range       { return e.Range }
func (e *BinaryExpr) SourceRange() Range      { return e.Range }
func (e *ConditionalExpr) SourceRange() Range { return e.Range }
func (e *ParenExpr) SourceRange() Range       { return e.Range }
func (e *ListExpr) SourceRange() Range        { return e.Range }
func (e *ObjectExpr) SourceRange() Range      { return e.Range }
func (e *CallExpr) SourceRange() Range        { return e.Range }
func (e *AttrAccessExpr) SourceRange() Range  { return e.Range }
func (e *IndexExpr) SourceRange() Range       { return e.Range }
