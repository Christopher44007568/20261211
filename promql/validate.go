package promql

// validateAST performs the small structural/semantic checks that are visible
// in the source tree. The parser already enforces grammar, function names and
// argument counts while constructing nodes.
func validateAST(node Node) *ParseError {
	switch n := node.(type) {
	case *NumberExpr, *StringExpr, *LabelMatcher:
		return nil
	case *VectorSelector:
		if n.Name == "" && len(n.Matchers) == 0 {
			return &ParseError{Code: CodeInvalidMatcher, Message: "vector selector must contain at least one label matcher", Position: n.Span}
		}
		if n.Name != "" {
			for _, matcher := range n.Matchers {
				if matcher.Name == "__name__" && !matcher.BareMetric {
					return &ParseError{Code: CodeInvalidMatcher, Message: "metric name must not be set twice", Position: n.Span}
				}
			}
		}
		for _, matcher := range n.Matchers {
			if err := validateAST(matcher); err != nil {
				return err
			}
		}
		return nil
	case *CallExpr:
		for _, arg := range n.Args {
			if err := validateAST(arg); err != nil {
				return err
			}
		}
		return nil
	case *AggregateExpr:
		if n.Param != nil {
			if err := validateAST(n.Param); err != nil {
				return err
			}
		}
		return validateAST(n.Expr)
	case *BinaryExpr:
		if n.ReturnBool && !isComparisonOperator(n.Op) {
			return &ParseError{Code: CodeInvalidSyntax, Message: "bool modifier can only be used on comparison operators", Position: n.OpRange}
		}
		if err := validateAST(n.LHS); err != nil {
			return err
		}
		return validateAST(n.RHS)
	case *UnaryExpr:
		return validateAST(n.Expr)
	case *ParenExpr:
		return validateAST(n.Expr)
	case *RangeSelector:
		if _, ok := n.Selector.(*VectorSelector); !ok {
			return &ParseError{Code: CodeInvalidSyntax, Message: "range selector can only be applied to a vector selector", Position: n.Span}
		}
		return validateAST(n.Selector)
	case *SubqueryExpr:
		if _, ok := n.Selector.(*VectorSelector); !ok {
			return &ParseError{Code: CodeInvalidSyntax, Message: "subquery can only be applied to a vector selector", Position: n.Span}
		}
		return validateAST(n.Selector)
	default:
		return nil
	}
}

func isComparisonOperator(op string) bool {
	switch op {
	case "==", "!=", "<=", ">=", "<", ">":
		return true
	default:
		return false
	}
}
