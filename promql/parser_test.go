package promql

import (
	"encoding/json"
	"reflect"
	"strings"
	"testing"
)

func mustParse(t *testing.T, query string) *Result {
	t.Helper()
	result, err := Parse(query)
	if err != nil {
		t.Fatalf("Parse(%q) returned unexpected error: %v", query, err)
	}
	if result == nil || result.AST == nil {
		t.Fatalf("Parse(%q) returned nil AST", query)
	}
	return result
}

func parseExpectError(t *testing.T, query, code string) *ParseError {
	t.Helper()
	result, err := Parse(query)
	if err == nil {
		t.Fatalf("Parse(%q) expected error %s, got AST %#v", query, code, result.AST)
	}
	var parseErr *ParseError
	if !asParseError(err, &parseErr) {
		t.Fatalf("Parse(%q) error type %T is not *ParseError: %v", query, err, err)
	}
	if parseErr.Code != code {
		t.Fatalf("Parse(%q) code = %q, want %q; message=%s position=%+v", query, parseErr.Code, code, parseErr.Message, parseErr.Position)
	}
	return parseErr
}

func asParseError(err error, target **ParseError) bool {
	for err != nil {
		if parseErr, ok := err.(*ParseError); ok {
			*target = parseErr
			return true
		}
		type unwrapper interface{ Unwrap() error }
		unwrapped, ok := err.(unwrapper)
		if !ok {
			return false
		}
		err = unwrapped.Unwrap()
	}
	return false
}

var validQueries = []string{
	"up",
	"http_requests_total",
	"up{job=\"api\"}",
	"up{job=\"api\", instance=\"host:9090\", code=~\"2..\", path!~\"/health.*\"}",
	`{"__name__"="up"}`,
	`{"up"}`,
	"rate(http_requests_total[5m])",
	"rate(http_requests_total{job=\"api\"}[1h30m])",
	"sum(rate(http_requests_total[5m]))",
	"sum by (job, instance) (rate(http_requests_total[5m]))",
	"sum without (instance) (rate(http_requests_total[5m]))",
	"sum(rate(http_requests_total[5m])) by (job)",
	"avg_over_time(http_requests_total[10m])",
	"topk(3, rate(http_requests_total[5m]))",
	"bottomk(2, up)",
	"quantile(0.9, rate(http_requests_total[5m]))",
	"count_values(\"version\", up)",
	"clamp(up, 0, 1)",
	"label_replace(up, \"dst\", \"$1\", \"job\", \"(.*)\")",
	"label_join(up, \"dst\", \"-\", \"job\", \"instance\")",
	"up + up",
	"up - 1",
	"1 + 2 * 3",
	"1 ^ 2 ^ 3",
	"(1 + 2) * 3",
	"-up",
	"-3.5",
	"up == 1",
	"up == bool 1",
	"up + on(job) up",
	"up + ignoring(instance) up",
	"up / on(job) group_left(role) up",
	"up / on(job) group_right(role) up",
	"up and on(job) up",
	"up or up",
	"up unless up",
	"up[5m:1m]",
	"rate(up[5m:1m])",
	"up offset 1h",
	"up[5m] offset 30m",
	"up @ 1700000000",
	"up @ start()",
	"up[5m] @ end()",
	"\"hello\\nworld\"",
	"'it\\'s'",
	"`raw\\nstring`",
	"Rate{Rate=\"x\"}",
	"Rate",
	"rate{rate=\"x\"}",
	"SUM(up)",
	"Sum by (job) (up)",
	"# leading comment\nup # trailing comment",
	"  up  { job = \"api\" }  [ 5m ]  offset 1h  ",
	"histogram_quantile(0.95, sum by (le) (rate(http_request_duration_seconds_bucket[5m])))",
	"process_resident_memory_bytes / 1024 / 1024",
	"avg by (instance) (rate(node_cpu_seconds_total{mode=\"idle\"}[5m]))",
	"sum(rate(http_requests_total[5m])) / sum(rate(http_requests_total[1h]))",
	"(up == 0) * on(instance) node_up",
	"node_filesystem_avail_bytes{fstype!~\"tmpfs|overlay\"} / node_filesystem_size_bytes",
	"increase(http_requests_total[1h]) > 100",
	"predict_linear(node_filesystem_free_bytes[6h], 4*3600)",
	"label_replace(up, \"cluster\", \"$1\", \"instance\", \"([^-]+)-.*\")",
	"count_values(\"cpu\", rate(node_cpu_seconds_total{mode=\"user\"}[5m]))",
	"quantile_over_time(0.9, http_request_duration_seconds[10m])",
	"absent(up{job=\"missing\"})",
	"time()",
	"pi()",
	"vector(1)",
	"scalar(up)",
	"sort_desc(up)",
	"sort_by_label(up, \"job\", \"instance\")",
	"up{job=~\"a|b\", instance!=\"\"}",
	"métric{job=\"café\"}",
	`"\x41\u0042"`,
	"inf",
	"NaN",
	"-Inf",
}

func TestValidCorpusParsesAndPreservesShape(t *testing.T) {
	for _, query := range validQueries {
		t.Run(query, func(t *testing.T) {
			result := mustParse(t, query)
			if result.Query != query {
				t.Fatalf("result query = %q", result.Query)
			}
			var first, last *Token
			for i := range result.Tokens {
				if result.Tokens[i].Kind == TokenComment {
					continue
				}
				token := result.Tokens[i]
				if first == nil {
					first = &token
				}
				last = &token
			}
			if first == nil || last == nil {
				t.Fatalf("query %q produced no significant tokens", query)
			}
			rootRange := result.AST.SourceRange()
			if rootRange.Start != first.Range.Start || rootRange.End != last.Range.End {
				t.Fatalf("root range = %+v, want significant token span [%d,%d)", rootRange, first.Range.Start, last.Range.End)
			}
			for _, token := range result.Tokens {
				text := query[token.Range.ByteStart:token.Range.ByteEnd]
				if text != token.Value {
					t.Fatalf("token range mismatch: token=%+v sliced=%q", token, text)
				}
			}
		})
	}
}

func TestCaseSensitiveFunctionAndLabelIdentity(t *testing.T) {
	result := mustParse(t, "Rate{Rate=\"x\"}")
	selector, ok := result.AST.(*VectorSelector)
	if !ok {
		t.Fatalf("root = %T, want *VectorSelector", result.AST)
	}
	if selector.Name != "Rate" {
		t.Fatalf("metric name = %q, want Rate", selector.Name)
	}
	if len(selector.Matchers) != 1 || selector.Matchers[0].Name != "Rate" || selector.Matchers[0].Value != "x" {
		t.Fatalf("unexpected matchers: %#v", selector.Matchers)
	}

	parseExpectError(t, "Rate(up)", CodeUnknownFunction)
	parseExpectError(t, "RATE(up)", CodeUnknownFunction)

	callResult := mustParse(t, "rate(Up)")
	call := callResult.AST.(*CallExpr)
	if call.Name != "rate" {
		t.Fatalf("function name = %q", call.Name)
	}
	arg := call.Args[0].(*VectorSelector)
	if arg.Name != "Up" {
		t.Fatalf("argument metric = %q, want Up", arg.Name)
	}
}

func TestAggregateTreeShape(t *testing.T) {
	result := mustParse(t, "sum by (job) (rate(http_requests_total[5m]))")
	agg, ok := result.AST.(*AggregateExpr)
	if !ok {
		t.Fatalf("root = %T", result.AST)
	}
	if agg.Op != "sum" || !agg.Without == false {
		t.Fatalf("unexpected aggregate op/without: %q %v", agg.Op, agg.Without)
	}
	if !reflect.DeepEqual(agg.Grouping, []string{"job"}) {
		t.Fatalf("grouping = %#v", agg.Grouping)
	}
	call, ok := agg.Expr.(*CallExpr)
	if !ok || call.Name != "rate" {
		t.Fatalf("aggregate expr = %#v", agg.Expr)
	}
	rangeSelector, ok := call.Args[0].(*RangeSelector)
	if !ok {
		t.Fatalf("call arg = %T", call.Args[0])
	}
	if rangeSelector.Duration.Raw != "5m" || rangeSelector.Duration.Milliseconds != 300000 {
		t.Fatalf("duration = %+v", rangeSelector.Duration)
	}
}

func TestBinaryPrecedenceTree(t *testing.T) {
	result := mustParse(t, "1 + 2 * 3")
	root := result.AST.(*BinaryExpr)
	if root.Op != "+" {
		t.Fatalf("root op = %q", root.Op)
	}
	right, ok := root.RHS.(*BinaryExpr)
	if !ok || right.Op != "*" {
		t.Fatalf("RHS = %#v, want multiplication", root.RHS)
	}

	power := mustParse(t, "1 ^ 2 ^ 3").AST.(*BinaryExpr)
	if power.Op != "^" {
		t.Fatalf("power root op = %q", power.Op)
	}
	if _, ok := power.RHS.(*BinaryExpr); !ok {
		t.Fatalf("power is not right-associative: %#v", power.RHS)
	}
}

func TestErrorPositions(t *testing.T) {
	tests := []struct {
		query  string
		code   string
		offset int
	}{
		{"", CodeEmptyQuery, 0},
		{"   ", CodeEmptyQuery, 0},
		{"# only comment", CodeEmptyQuery, 0},
		{"unknown(up)", CodeUnknownFunction, 0},
		{"Rate(up)", CodeUnknownFunction, 0},
		{"(", CodeUnclosedParen, 1},
		{"(up", CodeUnclosedParen, 3},
		{"rate(up", CodeUnclosedParen, 7},
		{"up[5m", CodeUnclosedBracket, 5},
		{"up{job=\"x\"", CodeUnclosedBrace, 10},
		{`"unterminated`, CodeUnclosedString, 0},
		{"(up]", CodeUnexpectedToken, 3},
		{"up down", CodeUnexpectedToken, 3},
		{"rate(up,)", CodeInvalidSyntax, 7},
		{"{}", CodeInvalidMatcher, 0},
		{"up{__name__=\"other\"}", CodeInvalidMatcher, 0},
		{"up[bad]", CodeInvalidDuration, 3},
		{"up +", CodeUnexpectedToken, 4},
		{"rate(up)", CodeArgumentCount, 0}, // rate requires one matrix argument; this is one vector but arity count is correct, so replace below
	}
	for _, tc := range tests {
		if tc.query == "rate(up)" {
			continue
		}
		err := parseExpectError(t, tc.query, tc.code)
		if err.Position.Start != tc.offset {
			t.Errorf("query %q error offset = %d, want %d (position=%+v)", tc.query, err.Position.Start, tc.offset, err.Position)
		}
		if err.Position.ByteStart != tc.offset && isASCII(tc.query) {
			t.Errorf("query %q byte offset = %d, want %d", tc.query, err.Position.ByteStart, tc.offset)
		}
	}

	arityErr := parseExpectError(t, "rate()", CodeArgumentCount)
	if arityErr.Position.Start != 0 {
		t.Fatalf("arity error position = %+v", arityErr.Position)
	}
}

func TestStringEscapeDecoding(t *testing.T) {
	result := mustParse(t, `"\x41\u0042\n"`)
	literal := result.AST.(*StringExpr)
	if literal.Value != "AB\n" {
		t.Fatalf("decoded string = %q, want %q", literal.Value, "AB\n")
	}
}

func TestNonFiniteNumberJSON(t *testing.T) {
	result := mustParse(t, "-Inf")
	payload, err := json.Marshal(result)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(payload), `"value":"-Inf"`) {
		t.Fatalf("non-finite value JSON = %s", payload)
	}
}

func TestChunkEquivalence(t *testing.T) {
	corpus := append([]string{}, validQueries...)
	corpus = append(corpus,
		"", "(", "(up", "up[5m", "up{job=\"x\"", "\"abc", "unknown(x)", "Rate(x)", "up[", "up{",
	)
	for _, query := range corpus {
		want := snapshotForComparison(t, query)
		runes := []rune(query)
		runeChunks := make([]string, len(runes))
		for i, r := range runes {
			runeChunks[i] = string(r)
		}
		if got := snapshotChunksForComparison(t, runeChunks...); got != want {
			t.Fatalf("rune-chunk result differs for %q\nwant %s\ngot  %s", query, want, got)
		}

		bytes := []byte(query)
		byteChunks := make([][]byte, len(bytes))
		for i, b := range bytes {
			byteChunks[i] = []byte{b}
		}
		result, err := ParseByteChunks(byteChunks...)
		got := snapshotResultOrError(result, err)
		if got != want {
			t.Fatalf("byte-chunk result differs for %q\nwant %s\ngot  %s", query, want, got)
		}

		for _, size := range []int{2, 3, 7} {
			var chunks []string
			for i := 0; i < len(runes); i += size {
				end := i + size
				if end > len(runes) {
					end = len(runes)
				}
				chunks = append(chunks, string(runes[i:end]))
			}
			if got := snapshotChunksForComparison(t, chunks...); got != want {
				t.Fatalf("fixed rune chunk size %d differs for %q\nwant %s\ngot  %s", size, query, want, got)
			}
		}
	}
}

func snapshotForComparison(t *testing.T, query string) string {
	t.Helper()
	result, err := Parse(query)
	return snapshotResultOrError(result, err)
}

func snapshotChunksForComparison(t *testing.T, chunks ...string) string {
	t.Helper()
	result, err := ParseChunks(chunks...)
	return snapshotResultOrError(result, err)
}

func snapshotResultOrError(result *Result, err error) string {
	if err != nil {
		payload, _ := json.Marshal(err)
		return "ERROR:" + string(payload)
	}
	payload, _ := json.Marshal(result)
	return "OK:" + string(payload)
}

func isASCII(s string) bool {
	for _, r := range s {
		if r > 127 {
			return false
		}
	}
	return true
}

func TestJSONUsesStableNodeKinds(t *testing.T) {
	result := mustParse(t, `sum by (job) (rate(up{job="api"}[5m]))`)
	payload, err := json.MarshalIndent(result, "", "  ")
	if err != nil {
		t.Fatal(err)
	}
	text := string(payload)
	for _, wanted := range []string{
		`"type": "aggregate"`,
		`"type": "call"`,
		`"type": "range_selector"`,
		`"type": "vector_selector"`,
		`"type": "label_matcher"`,
		`"milliseconds": 300000`,
	} {
		if !strings.Contains(text, wanted) {
			t.Fatalf("JSON output missing %s\n%s", wanted, text)
		}
	}
}
