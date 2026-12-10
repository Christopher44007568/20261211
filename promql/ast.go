package promql

import (
	"encoding/json"
	"math"
)

// Node is the common expression-tree interface. Every concrete node carries
// its exact source span.
type Node interface {
	NodeType() string
	SourceRange() Range
}

type Result struct {
	Query  string  `json:"query"`
	Tokens []Token `json:"tokens"`
	AST    Node    `json:"ast"`
}

type DurationValue struct {
	Raw          string `json:"raw"`
	Milliseconds int64  `json:"milliseconds"`
	Range        Range  `json:"range"`
}

type OffsetModifier struct {
	Type     string        `json:"type"`
	Duration DurationValue `json:"duration"`
	Range    Range         `json:"range"`
}

type AtModifier struct {
	Type      string   `json:"type"`
	Timestamp *float64 `json:"timestamp,omitempty"`
	Function  string   `json:"function,omitempty"`
	Range     Range    `json:"range"`
}

type selectorModifiers struct {
	Offset *OffsetModifier `json:"offset,omitempty"`
	At     *AtModifier     `json:"at,omitempty"`
}

type NumberExpr struct {
	Type       string  `json:"type"`
	Value      float64 `json:"value"`
	Raw        string  `json:"raw"`
	Duration   bool    `json:"duration,omitempty"`
	DurationMS int64   `json:"duration_ms,omitempty"`
	Span       Range   `json:"range"`
}

func (n *NumberExpr) NodeType() string   { return n.Type }
func (n *NumberExpr) SourceRange() Range { return n.Span }

// MarshalJSON keeps NaN and infinite scalars representable in the JSON
// contract because encoding/json cannot encode float64 non-finite values.
func (n *NumberExpr) MarshalJSON() ([]byte, error) {
	type plainNumber NumberExpr
	value := any(n.Value)
	switch {
	case math.IsNaN(n.Value):
		value = "NaN"
	case math.IsInf(n.Value, 1):
		value = "Inf"
	case math.IsInf(n.Value, -1):
		value = "-Inf"
	}
	return json.Marshal(struct {
		*plainNumber
		Value any `json:"value"`
	}{
		plainNumber: (*plainNumber)(n),
		Value:       value,
	})
}

type StringExpr struct {
	Type  string `json:"type"`
	Value string `json:"value"`
	Raw   string `json:"raw"`
	Span  Range  `json:"range"`
}

func (n *StringExpr) NodeType() string   { return n.Type }
func (n *StringExpr) SourceRange() Range { return n.Span }

type LabelMatcher struct {
	Type          string `json:"type"`
	Name          string `json:"name"`
	Operator      string `json:"operator"`
	Value         string `json:"value"`
	BareMetric    bool   `json:"bare_metric,omitempty"`
	NameRange     Range  `json:"name_range"`
	OperatorRange Range  `json:"operator_range"`
	ValueRange    Range  `json:"value_range"`
	Span          Range  `json:"range"`
}

func (m *LabelMatcher) NodeType() string   { return m.Type }
func (m *LabelMatcher) SourceRange() Range { return m.Span }

type VectorSelector struct {
	Type     string          `json:"type"`
	Name     string          `json:"name,omitempty"`
	Matchers []*LabelMatcher `json:"matchers"`
	selectorModifiers
	Span Range `json:"range"`
}

func (n *VectorSelector) NodeType() string   { return n.Type }
func (n *VectorSelector) SourceRange() Range { return n.Span }

type CallExpr struct {
	Type      string `json:"type"`
	Name      string `json:"name"`
	Args      []Node `json:"args"`
	NameRange Range  `json:"name_range"`
	Span      Range  `json:"range"`
}

func (n *CallExpr) NodeType() string   { return n.Type }
func (n *CallExpr) SourceRange() Range { return n.Span }

type AggregateExpr struct {
	Type           string   `json:"type"`
	Op             string   `json:"op"`
	OpRange        Range    `json:"op_range"`
	Param          Node     `json:"param,omitempty"`
	Expr           Node     `json:"expr"`
	Grouping       []string `json:"grouping,omitempty"`
	GroupingRanges []Range  `json:"grouping_ranges,omitempty"`
	Without        bool     `json:"without,omitempty"`
	ModifierRange  *Range   `json:"modifier_range,omitempty"`
	Span           Range    `json:"range"`
}

func (n *AggregateExpr) NodeType() string   { return n.Type }
func (n *AggregateExpr) SourceRange() Range { return n.Span }

type VectorMatching struct {
	Card          string   `json:"card"`
	On            bool     `json:"on"`
	Labels        []string `json:"labels"`
	LabelRanges   []Range  `json:"label_ranges,omitempty"`
	GroupCard     string   `json:"group_card,omitempty"`
	Include       []string `json:"include,omitempty"`
	IncludeRanges []Range  `json:"include_ranges,omitempty"`
	Span          Range    `json:"range"`
}

type BinaryExpr struct {
	Type       string          `json:"type"`
	Op         string          `json:"op"`
	OpRange    Range           `json:"op_range"`
	LHS        Node            `json:"lhs"`
	RHS        Node            `json:"rhs"`
	ReturnBool bool            `json:"return_bool,omitempty"`
	Matching   *VectorMatching `json:"matching"`
	Span       Range           `json:"range"`
}

func (n *BinaryExpr) NodeType() string   { return n.Type }
func (n *BinaryExpr) SourceRange() Range { return n.Span }

type UnaryExpr struct {
	Type    string `json:"type"`
	Op      string `json:"op"`
	OpRange Range  `json:"op_range"`
	Expr    Node   `json:"expr"`
	Span    Range  `json:"range"`
}

func (n *UnaryExpr) NodeType() string   { return n.Type }
func (n *UnaryExpr) SourceRange() Range { return n.Span }

type ParenExpr struct {
	Type string `json:"type"`
	Expr Node   `json:"expr"`
	Span Range  `json:"range"`
}

func (n *ParenExpr) NodeType() string   { return n.Type }
func (n *ParenExpr) SourceRange() Range { return n.Span }

type RangeSelector struct {
	Type     string        `json:"type"`
	Selector Node          `json:"selector"`
	Duration DurationValue `json:"duration"`
	selectorModifiers
	Span Range `json:"range"`
}

func (n *RangeSelector) NodeType() string   { return n.Type }
func (n *RangeSelector) SourceRange() Range { return n.Span }

type SubqueryExpr struct {
	Type     string         `json:"type"`
	Selector Node           `json:"selector"`
	Duration DurationValue  `json:"duration"`
	Step     *DurationValue `json:"step,omitempty"`
	selectorModifiers
	Span Range `json:"range"`
}

func (n *SubqueryExpr) NodeType() string   { return n.Type }
func (n *SubqueryExpr) SourceRange() Range { return n.Span }
