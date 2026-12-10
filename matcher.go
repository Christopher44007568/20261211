package hclstream

// matchBrace finds the closing brace for an opening brace immediately before
// start. It is lexical enough for template directives and nested strings.
func matchBrace(src []byte, start int) (int, bool) {
	stack := []byte{'{'}
	i := start
	for i < len(src) {
		b := src[i]
		switch {
		case b == '"':
			next, ok := skipQuotedLiteral(src, i)
			if !ok {
				return -1, false
			}
			i = next
		case b == '#':
			for i < len(src) && src[i] != '\n' {
				i++
			}
		case b == '/' && i+1 < len(src) && src[i+1] == '/':
			i += 2
			for i < len(src) && src[i] != '\n' {
				i++
			}
		case b == '/' && i+1 < len(src) && src[i+1] == '*':
			i += 2
			for i+1 < len(src) && !(src[i] == '*' && src[i+1] == '/') {
				i++
			}
			if i+1 >= len(src) {
				return -1, false
			}
			i += 2
		case b == '(' || b == '[' || b == '{':
			stack = append(stack, b)
			i++
		case b == ')' || b == ']' || b == '}':
			if len(stack) == 0 || !matchingBracket(stack[len(stack)-1], b) {
				return -1, false
			}
			stack = stack[:len(stack)-1]
			if len(stack) == 0 && b == '}' {
				return i, true
			}
			i++
		default:
			i++
		}
	}
	return -1, false
}

func matchingBracket(open, close byte) bool {
	return (open == '(' && close == ')') ||
		(open == '[' && close == ']') ||
		(open == '{' && close == '}')
}

// skipQuotedLiteral returns the index just after a double-quoted string. It
// understands escapes and template interpolations so quotes inside
// interpolated expressions do not terminate the outer string early.
func skipQuotedLiteral(src []byte, start int) (int, bool) {
	if start >= len(src) || src[start] != '"' {
		return start, false
	}
	i := start + 1
	for i < len(src) {
		switch src[i] {
		case '\\':
			i += 2
		case '"':
			return i + 1, true
		case '$', '%':
			if i+1 < len(src) && src[i+1] == '{' {
				end, ok := matchBrace(src, i+2)
				if !ok {
					return -1, false
				}
				i = end + 1
			} else {
				i++
			}
		default:
			i++
		}
	}
	return -1, false
}
