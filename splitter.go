package hclstream

// Item is one complete top-level body member extracted from the stream.
type Item struct {
	Data  []byte
	Base  Position
	End   Position
	Index int
}

type itemEmitter func(Item) error

type splitFrameKind byte

const (
	splitCode          splitFrameKind = 'c'
	splitString        splitFrameKind = 's'
	splitLineComment   splitFrameKind = 'l'
	splitBlockComment  splitFrameKind = 'b'
	splitHeredocHeader splitFrameKind = 'h'
	splitHeredocBody   splitFrameKind = 'H'
)

type splitFrame struct {
	kind          splitFrameKind
	depth         int
	interpolation bool
	marker        string
	indented      bool
	lineStart     int
	pending       byte
	escaped       bool
	pendingStar   bool
	lastByte      byte
}

// itemSplitter is a resumable lexical boundary scanner. It retains only the
// current top-level item. Chunk boundaries are visible only through the byte
// sequence and therefore cannot change item boundaries or positions.
type itemSplitter struct {
	item     []byte
	offset   int
	line     int
	column   int
	itemBase Position
	frames   []splitFrame
	emit     itemEmitter
	index    int
}

func newItemSplitter(emit itemEmitter) *itemSplitter {
	return &itemSplitter{
		line:     1,
		column:   1,
		itemBase: Position{Line: 1, Column: 1},
		frames:   []splitFrame{{kind: splitCode}},
		emit:     emit,
	}
}

func (s *itemSplitter) position() Position {
	return Position{Offset: s.offset, Line: s.line, Column: s.column}
}

func (s *itemSplitter) advance(b byte) {
	s.offset++
	if b == '\n' {
		s.line++
		s.column = 1
	} else {
		s.column++
	}
}

func (s *itemSplitter) top() *splitFrame {
	return &s.frames[len(s.frames)-1]
}

func (s *itemSplitter) feed(chunk []byte) error {
	for _, b := range chunk {
		if err := s.processByte(b); err != nil {
			return err
		}
	}
	return nil
}

func (s *itemSplitter) finish() error {
	if len(s.item) == 0 {
		return nil
	}
	item := Item{
		Data:  s.item,
		Base:  s.itemBase,
		End:   s.position(),
		Index: s.index,
	}
	s.index++
	err := s.emit(item)
	s.item = nil
	return err
}

func (s *itemSplitter) emitAtSeparator(separator byte, separatorPos Position) error {
	s.index++
	s.appendByte(separator)
	s.advance(separator)
	item := Item{
		Data:  s.item,
		Base:  s.itemBase,
		End:   s.position(),
		Index: s.index - 1,
	}
	err := s.emit(item)
	s.item = nil
	s.itemBase = s.position()
	s.frames = []splitFrame{{kind: splitCode}}
	return err
}

func (s *itemSplitter) appendByte(b byte) {
	s.item = append(s.item, b)
}

func (s *itemSplitter) processByte(b byte) error {
	pos := s.position()
	frame := s.top()

	switch frame.kind {
	case splitLineComment:
		if b == '\n' {
			s.frames = s.frames[:len(s.frames)-1]
			return s.handleCodeSeparator(b, pos)
		}
		s.appendByte(b)
		s.advance(b)
		return nil

	case splitBlockComment:
		s.appendByte(b)
		if frame.pendingStar && b == '/' {
			s.frames = s.frames[:len(s.frames)-1]
		}
		frame.pendingStar = b == '*'
		s.advance(b)
		return nil

	case splitString:
		return s.processStringByte(b, frame)

	case splitHeredocHeader:
		return s.processHeredocHeaderByte(b, frame)

	case splitHeredocBody:
		return s.processHeredocBodyByte(b, frame)

	default:
		return s.processCodeByte(b, pos, frame)
	}
}

func (s *itemSplitter) processStringByte(b byte, frame *splitFrame) error {
	s.appendByte(b)

	if frame.escaped {
		frame.escaped = false
		s.advance(b)
		return nil
	}
	if b == '\\' {
		frame.escaped = true
		s.advance(b)
		return nil
	}
	if b == '"' {
		s.frames = s.frames[:len(s.frames)-1]
		if len(s.frames) > 0 && s.top().kind == splitCode {
			s.top().lastByte = '"'
		}
		s.advance(b)
		return nil
	}
	if frame.pending != 0 {
		lead := frame.pending
		frame.pending = 0
		if b == '{' && (lead == '$' || lead == '%') {
			s.frames = append(s.frames, splitFrame{kind: splitCode, depth: 1, interpolation: true})
			s.advance(b)
			return nil
		}
		s.advance(b)
		return nil
	}
	if b == '$' || b == '%' {
		frame.pending = b
		s.advance(b)
		return nil
	}
	s.advance(b)
	return nil
}

func (s *itemSplitter) processHeredocHeaderByte(b byte, frame *splitFrame) error {
	s.appendByte(b)

	if b == '-' && frame.marker == "" {
		frame.indented = true
	} else if isMarkerByte(b) {
		frame.marker += string(b)
	} else if b == '\n' {
		if frame.marker == "" {
			s.frames = s.frames[:len(s.frames)-1]
			return s.handleCodeSeparator(b, s.position())
		}
		frame.kind = splitHeredocBody
		frame.lineStart = len(s.item)
		s.advance(b)
		return nil
	}

	s.advance(b)
	return nil
}

func (s *itemSplitter) processHeredocBodyByte(b byte, frame *splitFrame) error {
	if b != '\n' {
		s.appendByte(b)
		s.advance(b)
		return nil
	}

	line := s.item[frame.lineStart:]
	if isHeredocTerminatorLine(frame.marker, frame.indented, line) {
		s.frames = s.frames[:len(s.frames)-1]
		return s.handleCodeSeparator(b, s.position())
	}

	s.appendByte(b)
	s.advance(b)
	frame.lineStart = len(s.item)
	return nil
}

func (s *itemSplitter) processCodeByte(b byte, pos Position, frame *splitFrame) error {
	if frame.pending != 0 {
		lead := frame.pending
		frame.pending = 0
		if lead == '<' && b == '<' {
			s.appendByte(b)
			s.frames = append(s.frames, splitFrame{kind: splitHeredocHeader})
			s.advance(b)
			return nil
		}
		if lead == '/' && b == '*' {
			s.appendByte(b)
			s.frames = append(s.frames, splitFrame{kind: splitBlockComment})
			s.advance(b)
			return nil
		}
		if lead == '/' && b == '/' {
			s.appendByte(b)
			s.frames = append(s.frames, splitFrame{kind: splitLineComment})
			s.advance(b)
			return nil
		}
	}

	switch b {
	case '<', '/':
		frame.pending = b
		frame.lastByte = b
		s.appendByte(b)
		s.advance(b)
		return nil
	case '"':
		frame.lastByte = '"'
		s.appendByte(b)
		s.frames = append(s.frames, splitFrame{kind: splitString})
		s.advance(b)
		return nil
	case '#':
		frame.lastByte = '#'
		s.appendByte(b)
		s.frames = append(s.frames, splitFrame{kind: splitLineComment})
		s.advance(b)
		return nil
	case '(', '[', '{':
		frame.depth++
		frame.lastByte = b
		s.appendByte(b)
		s.advance(b)
		return nil
	case ')', ']', '}':
		if b == '}' && frame.interpolation && frame.depth == 1 {
			s.appendByte(b)
			s.advance(b)
			s.frames = s.frames[:len(s.frames)-1]
			return nil
		}
		if frame.depth > 0 {
			frame.depth--
		}
		frame.lastByte = b
		s.appendByte(b)
		s.advance(b)
		return nil
	case '\n', ';':
		if frame.depth == 0 && (b == ';' || !itemContinuesAfterNewline(frame.lastByte)) {
			return s.emitAtSeparator(b, pos)
		}
		s.appendByte(b)
		s.advance(b)
		return nil
	default:
		if b != ' ' && b != '\t' && b != '\r' {
			frame.lastByte = b
		}
		s.appendByte(b)
		s.advance(b)
		return nil
	}
}

func (s *itemSplitter) handleCodeSeparator(b byte, pos Position) error {
	frame := s.top()
	if frame.kind == splitCode && frame.depth == 0 && (b == ';' || !itemContinuesAfterNewline(frame.lastByte)) {
		return s.emitAtSeparator(b, pos)
	}
	s.appendByte(b)
	s.advance(b)
	return nil
}

func itemContinuesAfterNewline(last byte) bool {
	switch last {
	case '=', '+', '-', '*', '/', '%', '<', '>', '&', '|', '!', '?', ':', ',', '.', '(', '[', '{':
		return true
	default:
		return false
	}
}

func isMarkerByte(b byte) bool {
	return b == '_' || (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z') || (b >= '0' && b <= '9')
}

func isHeredocTerminatorLine(marker string, indented bool, line []byte) bool {
	if marker == "" {
		return false
	}
	i := 0
	if indented {
		for i < len(line) && (line[i] == ' ' || line[i] == '\t') {
			i++
		}
	}
	if i+len(marker) > len(line) {
		return false
	}
	for j := 0; j < len(marker); j++ {
		if line[i+j] != marker[j] {
			return false
		}
	}
	i += len(marker)
	for i < len(line) && (line[i] == ' ' || line[i] == '\t' || line[i] == '\r') {
		i++
	}
	return i == len(line)
}
