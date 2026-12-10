package hclstream

// Node is implemented by every syntax-tree node.
type Node interface {
	nodeMarker()
}

// Expression is implemented by expression nodes.
type Expression interface {
	Node
	expressionMarker()
	SourceRange() Range
}

// File is the complete parsed configuration.
type File struct {
	Range    Range     `json:"range"`
	Body     *Body     `json:"body"`
	Comments []Comment `json:"comments,omitempty"`
}

func (*File) nodeMarker() {}

// Body contains source-order body items. The concrete item types preserve
// whether a member is an attribute or a nested block.
type Body struct {
	Range Range  `json:"range"`
	Items []Node `json:"items"`
}

func (*Body) nodeMarker() {}

// Comment retains lexical comments without making them part of configuration
// values.
type Comment struct {
	Kind  string `json:"kind"`
	Text  string `json:"text"`
	Range Range  `json:"range"`
}

// Attribute is name = expression.
type Attribute struct {
	Name        string     `json:"name"`
	NameRange   Range      `json:"nameRange"`
	EqualsRange Range      `json:"equalsRange"`
	Value       Expression `json:"value"`
	Range       Range      `json:"range"`
}

func (*Attribute) nodeMarker() {}

// Label is one block label. Quoted labels retain their decoded value.
type Label struct {
	Value  string `json:"value"`
	Quoted bool   `json:"quoted"`
	Range  Range  `json:"range"`
}

// Block is a labeled or unlabeled configuration block.
type Block struct {
	Type       string  `json:"type"`
	TypeRange  Range   `json:"typeRange"`
	Labels     []Label `json:"labels,omitempty"`
	OpenRange  Range   `json:"openRange"`
	Body       *Body   `json:"body"`
	CloseRange Range   `json:"closeRange"`
	Range      Range   `json:"range"`
}

func (*Block) nodeMarker() {}

// LiteralExpr represents null, booleans and numbers. Strings and templates use
// TemplateExpr so interpolation boundaries remain visible.
type LiteralExpr struct {
	Kind  string `json:"kind"`
	Value any    `json:"value,omitempty"`
	Range Range  `json:"range"`
}

func (*LiteralExpr) nodeMarker()       {}
func (*LiteralExpr) expressionMarker() {}

// IdentifierExpr is a bare reference or keyword-like name.
type IdentifierExpr struct {
	Name  string `json:"name"`
	Range Range  `json:"range"`
}

func (*IdentifierExpr) nodeMarker()       {}
func (*IdentifierExpr) expressionMarker() {}

// TemplatePart is one text, interpolation or directive segment.
type TemplatePart interface {
	templatePartMarker()
}

// TextPart is decoded template text between dynamic segments.
type TextPart struct {
	Text  string `json:"text"`
	Range Range  `json:"range"`
}

func (*TextPart) templatePartMarker() {}

// InterpolationPart is ${expression} or the equivalent template interpolation.
type InterpolationPart struct {
	Expression Expression `json:"expression"`
	Range      Range      `json:"range"`
}

func (*InterpolationPart) templatePartMarker() {}

// DirectivePart preserves %{...} template directives as explicit nodes instead
// of skipping their source.
type DirectivePart struct {
	Raw   string `json:"raw"`
	Range Range  `json:"range"`
}

func (*DirectivePart) templatePartMarker() {}

// TemplateExpr covers both double-quoted templates and heredocs.
type TemplateExpr struct {
	Style    string         `json:"style"`
	Marker   string         `json:"marker,omitempty"`
	Indented bool           `json:"indented,omitempty"`
	Parts    []TemplatePart `json:"parts"`
	Range    Range          `json:"range"`
}

func (*TemplateExpr) nodeMarker()       {}
func (*TemplateExpr) expressionMarker() {}

// UnaryExpr covers unary minus and logical not.
type UnaryExpr struct {
	Op      string     `json:"op"`
	OpRange Range      `json:"opRange"`
	Operand Expression `json:"operand"`
	Range   Range      `json:"range"`
}

func (*UnaryExpr) nodeMarker()       {}
func (*UnaryExpr) expressionMarker() {}

// BinaryExpr is a binary operator expression.
type BinaryExpr struct {
	Op      string     `json:"op"`
	OpRange Range      `json:"opRange"`
	Left    Expression `json:"left"`
	Right   Expression `json:"right"`
	Range   Range      `json:"range"`
}

func (*BinaryExpr) nodeMarker()       {}
func (*BinaryExpr) expressionMarker() {}

// ConditionalExpr is condition ? then : else.
type ConditionalExpr struct {
	Condition     Expression `json:"condition"`
	QuestionRange Range      `json:"questionRange"`
	Then          Expression `json:"then"`
	ColonRange    Range      `json:"colonRange"`
	Else          Expression `json:"else"`
	Range         Range      `json:"range"`
}

func (*ConditionalExpr) nodeMarker()       {}
func (*ConditionalExpr) expressionMarker() {}

// ParenExpr preserves explicit grouping.
type ParenExpr struct {
	Inner Expression `json:"inner"`
	Range Range      `json:"range"`
}

func (*ParenExpr) nodeMarker()       {}
func (*ParenExpr) expressionMarker() {}

// ListExpr is a tuple/list constructor.
type ListExpr struct {
	Elements []Expression `json:"elements"`
	Range    Range        `json:"range"`
}

func (*ListExpr) nodeMarker()       {}
func (*ListExpr) expressionMarker() {}

// ObjectField is one object constructor field.
type ObjectField struct {
	Key       Expression `json:"key"`
	KeyText   string     `json:"keyText,omitempty"`
	Separator string     `json:"separator"`
	Value     Expression `json:"value"`
	Range     Range      `json:"range"`
}

// ObjectExpr is an object constructor such as { name = "x" }.
type ObjectExpr struct {
	Fields []ObjectField `json:"fields"`
	Range  Range         `json:"range"`
}

func (*ObjectExpr) nodeMarker()       {}
func (*ObjectExpr) expressionMarker() {}

// CallExpr is a function or method call.
type CallExpr struct {
	Callee          Expression   `json:"callee"`
	Name            string       `json:"name,omitempty"`
	NameRange       Range        `json:"nameRange"`
	Args            []Expression `json:"args"`
	OpenParenRange  Range        `json:"openParenRange"`
	CloseParenRange Range        `json:"closeParenRange"`
	Range           Range        `json:"range"`
}

func (*CallExpr) nodeMarker()       {}
func (*CallExpr) expressionMarker() {}

// AttrAccessExpr is target.name.
type AttrAccessExpr struct {
	Target    Expression `json:"target"`
	Name      string     `json:"name"`
	NameRange Range      `json:"nameRange"`
	Range     Range      `json:"range"`
}

func (*AttrAccessExpr) nodeMarker()       {}
func (*AttrAccessExpr) expressionMarker() {}

// IndexExpr is target[index].
type IndexExpr struct {
	Target     Expression `json:"target"`
	Index      Expression `json:"index"`
	OpenRange  Range      `json:"openRange"`
	CloseRange Range      `json:"closeRange"`
	Range      Range      `json:"range"`
}

func (*IndexExpr) nodeMarker()       {}
func (*IndexExpr) expressionMarker() {}
