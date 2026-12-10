package promql

import (
	"fmt"
	"regexp"
	"strconv"
	"strings"
)

type FunctionSpec struct {
	Name    string
	MinArgs int
	MaxArgs int // -1 means unbounded
}

var functionSpecs = map[string]FunctionSpec{
	"abs":                          {Name: "abs", MinArgs: 1, MaxArgs: 1},
	"absent":                       {Name: "absent", MinArgs: 1, MaxArgs: 1},
	"absent_over_time":             {Name: "absent_over_time", MinArgs: 1, MaxArgs: 1},
	"acos":                         {Name: "acos", MinArgs: 1, MaxArgs: 1},
	"acosh":                        {Name: "acosh", MinArgs: 1, MaxArgs: 1},
	"asin":                         {Name: "asin", MinArgs: 1, MaxArgs: 1},
	"asinh":                        {Name: "asinh", MinArgs: 1, MaxArgs: 1},
	"atan":                         {Name: "atan", MinArgs: 1, MaxArgs: 1},
	"atanh":                        {Name: "atanh", MinArgs: 1, MaxArgs: 1},
	"avg_over_time":                {Name: "avg_over_time", MinArgs: 1, MaxArgs: 1},
	"ceil":                         {Name: "ceil", MinArgs: 1, MaxArgs: 1},
	"changes":                      {Name: "changes", MinArgs: 1, MaxArgs: 1},
	"clamp":                        {Name: "clamp", MinArgs: 3, MaxArgs: 3},
	"clamp_max":                    {Name: "clamp_max", MinArgs: 2, MaxArgs: 2},
	"clamp_min":                    {Name: "clamp_min", MinArgs: 2, MaxArgs: 2},
	"cos":                          {Name: "cos", MinArgs: 1, MaxArgs: 1},
	"cosh":                         {Name: "cosh", MinArgs: 1, MaxArgs: 1},
	"count_over_time":              {Name: "count_over_time", MinArgs: 1, MaxArgs: 1},
	"days_in_month":                {Name: "days_in_month", MinArgs: 1, MaxArgs: 2},
	"day_of_month":                 {Name: "day_of_month", MinArgs: 1, MaxArgs: 2},
	"day_of_week":                  {Name: "day_of_week", MinArgs: 1, MaxArgs: 2},
	"day_of_year":                  {Name: "day_of_year", MinArgs: 1, MaxArgs: 2},
	"deg":                          {Name: "deg", MinArgs: 1, MaxArgs: 1},
	"end":                          {Name: "end", MinArgs: 0, MaxArgs: 0},
	"delta":                        {Name: "delta", MinArgs: 1, MaxArgs: 1},
	"deriv":                        {Name: "deriv", MinArgs: 1, MaxArgs: 1},
	"exp":                          {Name: "exp", MinArgs: 1, MaxArgs: 1},
	"first_over_time":              {Name: "first_over_time", MinArgs: 1, MaxArgs: 1},
	"floor":                        {Name: "floor", MinArgs: 1, MaxArgs: 1},
	"histogram_avg":                {Name: "histogram_avg", MinArgs: 1, MaxArgs: 1},
	"histogram_count":              {Name: "histogram_count", MinArgs: 1, MaxArgs: 1},
	"histogram_sum":                {Name: "histogram_sum", MinArgs: 1, MaxArgs: 1},
	"histogram_stddev":             {Name: "histogram_stddev", MinArgs: 1, MaxArgs: 1},
	"histogram_stdvar":             {Name: "histogram_stdvar", MinArgs: 1, MaxArgs: 1},
	"histogram_fraction":           {Name: "histogram_fraction", MinArgs: 3, MaxArgs: 3},
	"histogram_quantile":           {Name: "histogram_quantile", MinArgs: 2, MaxArgs: 2},
	"histogram_quantiles":          {Name: "histogram_quantiles", MinArgs: 4, MaxArgs: 13},
	"double_exponential_smoothing": {Name: "double_exponential_smoothing", MinArgs: 3, MaxArgs: 3},
	"hour":                         {Name: "hour", MinArgs: 1, MaxArgs: 2},
	"idelta":                       {Name: "idelta", MinArgs: 1, MaxArgs: 1},
	"increase":                     {Name: "increase", MinArgs: 1, MaxArgs: 1},
	"info":                         {Name: "info", MinArgs: 1, MaxArgs: 2},
	"integral":                     {Name: "integral", MinArgs: 1, MaxArgs: 2},
	"irate":                        {Name: "irate", MinArgs: 1, MaxArgs: 1},
	"label_replace":                {Name: "label_replace", MinArgs: 5, MaxArgs: 5},
	"label_join":                   {Name: "label_join", MinArgs: 3, MaxArgs: -1},
	"max_of":                       {Name: "max_of", MinArgs: 2, MaxArgs: 2},
	"last_over_time":               {Name: "last_over_time", MinArgs: 1, MaxArgs: 1},
	"min_of":                       {Name: "min_of", MinArgs: 2, MaxArgs: 2},
	"ln":                           {Name: "ln", MinArgs: 1, MaxArgs: 1},
	"log10":                        {Name: "log10", MinArgs: 1, MaxArgs: 1},
	"log2":                         {Name: "log2", MinArgs: 1, MaxArgs: 1},
	"mad_over_time":                {Name: "mad_over_time", MinArgs: 1, MaxArgs: 1},
	"max_over_time":                {Name: "max_over_time", MinArgs: 1, MaxArgs: 1},
	"min_over_time":                {Name: "min_over_time", MinArgs: 1, MaxArgs: 1},
	"ts_of_first_over_time":        {Name: "ts_of_first_over_time", MinArgs: 1, MaxArgs: 1},
	"ts_of_max_over_time":          {Name: "ts_of_max_over_time", MinArgs: 1, MaxArgs: 1},
	"ts_of_min_over_time":          {Name: "ts_of_min_over_time", MinArgs: 1, MaxArgs: 1},
	"ts_of_last_over_time":         {Name: "ts_of_last_over_time", MinArgs: 1, MaxArgs: 1},
	"minute":                       {Name: "minute", MinArgs: 1, MaxArgs: 2},
	"month":                        {Name: "month", MinArgs: 1, MaxArgs: 2},
	"pi":                           {Name: "pi", MinArgs: 0, MaxArgs: 0},
	"predict_linear":               {Name: "predict_linear", MinArgs: 2, MaxArgs: 2},
	"present_over_time":            {Name: "present_over_time", MinArgs: 1, MaxArgs: 1},
	"quantile_over_time":           {Name: "quantile_over_time", MinArgs: 2, MaxArgs: 2},
	"rad":                          {Name: "rad", MinArgs: 1, MaxArgs: 1},
	"range":                        {Name: "range", MinArgs: 0, MaxArgs: 0},
	"rate":                         {Name: "rate", MinArgs: 1, MaxArgs: 1},
	"resets":                       {Name: "resets", MinArgs: 1, MaxArgs: 1},
	"round":                        {Name: "round", MinArgs: 1, MaxArgs: 2},
	"scalar":                       {Name: "scalar", MinArgs: 1, MaxArgs: 1},
	"sgn":                          {Name: "sgn", MinArgs: 1, MaxArgs: 1},
	"sin":                          {Name: "sin", MinArgs: 1, MaxArgs: 1},
	"sinh":                         {Name: "sinh", MinArgs: 1, MaxArgs: 1},
	"sort":                         {Name: "sort", MinArgs: 1, MaxArgs: 1},
	"sort_desc":                    {Name: "sort_desc", MinArgs: 1, MaxArgs: 1},
	"sort_by_label":                {Name: "sort_by_label", MinArgs: 1, MaxArgs: -1},
	"sort_by_label_desc":           {Name: "sort_by_label_desc", MinArgs: 1, MaxArgs: -1},
	"sqrt":                         {Name: "sqrt", MinArgs: 1, MaxArgs: 1},
	"start":                        {Name: "start", MinArgs: 0, MaxArgs: 0},
	"start_timestamp":              {Name: "start_timestamp", MinArgs: 1, MaxArgs: 1},
	"step":                         {Name: "step", MinArgs: 0, MaxArgs: 0},
	"stddev_over_time":             {Name: "stddev_over_time", MinArgs: 1, MaxArgs: 1},
	"stdvar_over_time":             {Name: "stdvar_over_time", MinArgs: 1, MaxArgs: 1},
	"sum_over_time":                {Name: "sum_over_time", MinArgs: 1, MaxArgs: 1},
	"tan":                          {Name: "tan", MinArgs: 1, MaxArgs: 1},
	"tanh":                         {Name: "tanh", MinArgs: 1, MaxArgs: 1},
	"time":                         {Name: "time", MinArgs: 0, MaxArgs: 0},
	"timestamp":                    {Name: "timestamp", MinArgs: 1, MaxArgs: 1},
	"vector":                       {Name: "vector", MinArgs: 1, MaxArgs: 1},
	"year":                         {Name: "year", MinArgs: 1, MaxArgs: 2},
}

type AggregateSpec struct {
	Op       string
	HasParam bool
	MinArgs  int
	MaxArgs  int
}

var aggregateSpecs = map[string]AggregateSpec{
	"sum":          {Op: "sum", MinArgs: 1, MaxArgs: 1},
	"avg":          {Op: "avg", MinArgs: 1, MaxArgs: 1},
	"count":        {Op: "count", MinArgs: 1, MaxArgs: 1},
	"min":          {Op: "min", MinArgs: 1, MaxArgs: 1},
	"max":          {Op: "max", MinArgs: 1, MaxArgs: 1},
	"group":        {Op: "group", MinArgs: 1, MaxArgs: 1},
	"stddev":       {Op: "stddev", MinArgs: 1, MaxArgs: 1},
	"stdvar":       {Op: "stdvar", MinArgs: 1, MaxArgs: 1},
	"topk":         {Op: "topk", HasParam: true, MinArgs: 2, MaxArgs: 2},
	"bottomk":      {Op: "bottomk", HasParam: true, MinArgs: 2, MaxArgs: 2},
	"count_values": {Op: "count_values", HasParam: true, MinArgs: 2, MaxArgs: 2},
	"quantile":     {Op: "quantile", HasParam: true, MinArgs: 2, MaxArgs: 2},
	"limitk":       {Op: "limitk", HasParam: true, MinArgs: 2, MaxArgs: 2},
	"limit_ratio":  {Op: "limit_ratio", HasParam: true, MinArgs: 2, MaxArgs: 2},
}

func canonicalKeyword(value string) string {
	return strings.ToLower(value)
}

// ParseDurationMilliseconds parses PromQL's ordered duration syntax. Units
// must appear from largest to smallest: y, w, d, h, m, s, ms.
func ParseDurationMilliseconds(input string) (int64, error) {
	if input == "0" {
		return 0, nil
	}
	if input == "" {
		return 0, fmt.Errorf("empty duration")
	}
	units := []struct {
		unit  string
		ms    int64
		order int
	}{
		{"ms", 1, 7},
		{"s", 1000, 6},
		{"m", 60 * 1000, 5},
		{"h", 60 * 60 * 1000, 4},
		{"d", 24 * 60 * 60 * 1000, 3},
		{"w", 7 * 24 * 60 * 60 * 1000, 2},
		{"y", 365 * 24 * 60 * 60 * 1000, 1},
	}
	remaining := input
	var total int64
	lastOrder := 0
	for remaining != "" {
		digitEnd := 0
		for digitEnd < len(remaining) && remaining[digitEnd] >= '0' && remaining[digitEnd] <= '9' {
			digitEnd++
		}
		if digitEnd == 0 {
			return 0, fmt.Errorf("duration %q must start with a number", input)
		}
		value, err := strconv.ParseInt(remaining[:digitEnd], 10, 64)
		if err != nil {
			return 0, fmt.Errorf("duration number overflow in %q", input)
		}
		remaining = remaining[digitEnd:]

		matched := false
		for _, u := range units {
			if strings.HasPrefix(remaining, u.unit) {
				if u.order <= lastOrder {
					return 0, fmt.Errorf("duration units are out of order in %q", input)
				}
				if value > (1<<62)/u.ms {
					return 0, fmt.Errorf("duration %q is out of range", input)
				}
				part := value * u.ms
				if total > (1<<62)-part {
					return 0, fmt.Errorf("duration %q is out of range", input)
				}
				total += part
				lastOrder = u.order
				remaining = remaining[len(u.unit):]
				matched = true
				break
			}
		}
		if !matched {
			return 0, fmt.Errorf("unknown or missing duration unit in %q", input)
		}
	}
	return total, nil
}

func decodePromQLString(raw string) (string, error) {
	if len(raw) < 2 {
		return "", fmt.Errorf("invalid string literal")
	}
	quote := raw[0]
	if quote == '`' {
		if raw[len(raw)-1] != '`' {
			return "", fmt.Errorf("unterminated raw string")
		}
		return raw[1 : len(raw)-1], nil
	}
	if raw[len(raw)-1] != quote {
		return "", fmt.Errorf("unterminated string")
	}
	var b strings.Builder
	for i := 1; i < len(raw)-1; i++ {
		c := raw[i]
		if c != '\\' {
			b.WriteByte(c)
			continue
		}
		i++
		if i >= len(raw)-1 {
			return "", fmt.Errorf("invalid escape at end of string")
		}
		esc := raw[i]
		switch esc {
		case 'a':
			b.WriteByte('\a')
		case 'b':
			b.WriteByte('\b')
		case 'f':
			b.WriteByte('\f')
		case 'n':
			b.WriteByte('\n')
		case 'r':
			b.WriteByte('\r')
		case 't':
			b.WriteByte('\t')
		case 'v':
			b.WriteByte('\v')
		case '\\':
			b.WriteByte('\\')
		case '\'':
			b.WriteByte('\'')
		case '"':
			b.WriteByte('"')
		case 'x':
			digits, ok := fixedHexDigits(raw, i+1, 2)
			if !ok {
				return "", fmt.Errorf("invalid \\x escape")
			}
			value, err := strconv.ParseUint(digits, 16, 8)
			if err != nil {
				return "", fmt.Errorf("invalid \\x escape")
			}
			b.WriteByte(byte(value))
			i += 2
		case 'u':
			digits, ok := fixedHexDigits(raw, i+1, 4)
			if !ok {
				return "", fmt.Errorf("invalid \\u escape")
			}
			value, err := strconv.ParseUint(digits, 16, 32)
			if err != nil {
				return "", fmt.Errorf("invalid \\u escape")
			}
			b.WriteRune(rune(value))
			i += 4
		case 'U':
			digits, ok := fixedHexDigits(raw, i+1, 8)
			if !ok {
				return "", fmt.Errorf("invalid \\U escape")
			}
			value, err := strconv.ParseUint(digits, 16, 32)
			if err != nil || value > 0x10FFFF {
				return "", fmt.Errorf("invalid \\U escape")
			}
			b.WriteRune(rune(value))
			i += 8
		default:
			if esc >= '0' && esc <= '7' {
				end := i + 1
				for end < len(raw)-1 && end < i+3 && raw[end] >= '0' && raw[end] <= '7' {
					end++
				}
				value, err := strconv.ParseUint(raw[i:end], 8, 8)
				if err != nil {
					return "", fmt.Errorf("invalid octal escape")
				}
				b.WriteByte(byte(value))
				i = end - 1
			} else {
				b.WriteByte(esc)
			}
		}
	}
	return b.String(), nil
}

func fixedHexDigits(raw string, start, count int) (string, bool) {
	end := start + count
	if start < 0 || end > len(raw)-1 {
		return "", false
	}
	digits := raw[start:end]
	for _, r := range digits {
		if !((r >= '0' && r <= '9') || (r >= 'a' && r <= 'f') || (r >= 'A' && r <= 'F')) {
			return "", false
		}
	}
	return digits, true
}

func validateRegexp(pattern string) error {
	_, err := regexp.Compile(pattern)
	return err
}
