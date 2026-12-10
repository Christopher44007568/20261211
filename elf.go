package dwarfline

import (
	"bytes"
	stddwarf "debug/dwarf"
	"debug/elf"
	"io"
	"os"
)

// ParseFile auto-detects a raw DWARF line stream and an ELF object or
// executable. For ELF inputs it reads the exact .debug_line section and passes
// .debug_str and .debug_line_str to DWARF 5 string forms.
func ParseFile(path string) (*Report, error) {
	return ParseFileWithOptions(path, Options{})
}

// ParseFileWithOptions is the option-bearing form of ParseFile.
func ParseFileWithOptions(path string, options Options) (*Report, error) {
	file, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer file.Close()

	magic := make([]byte, 4)
	_, readErr := io.ReadFull(file, magic)
	if readErr != nil && readErr != io.EOF && readErr != io.ErrUnexpectedEOF {
		return nil, readErr
	}
	if _, err := file.Seek(0, io.SeekStart); err != nil {
		return nil, err
	}

	if string(magic) == "\x7fELF" {
		return parseELFFile(file, options)
	}
	report := ParseReaderWithOptions(file, options)
	return report, reportError(report)
}

// ParseELFBytes parses the .debug_line section from an in-memory ELF image.
func ParseELFBytes(data []byte, options Options) (*Report, error) {
	return parseELFReaderAt(bytes.NewReader(data), options)
}

func parseELFFile(file *os.File, options Options) (*Report, error) {
	return parseELFReaderAt(file, options)
}

func parseELFReaderAt(reader io.ReaderAt, options Options) (*Report, error) {
	elfFile, err := elf.NewFile(reader)
	if err != nil {
		return nil, err
	}
	defer elfFile.Close()

	lineSection := elfFile.Section(".debug_line")
	if lineSection == nil {
		return &Report{
			Format:  "elf-debug-line/v1",
			Endian:  elfFile.ByteOrder.String(),
			Units:   []*Unit{},
			Records: []Record{},
		}, nil
	}

	lineData, err := lineSection.Data()
	if err != nil {
		return nil, err
	}
	options.ByteOrder = elfFile.ByteOrder
	if options.DebugStr == nil {
		if section := elfFile.Section(".debug_str"); section != nil {
			if data, dataErr := section.Data(); dataErr == nil {
				options.DebugStr = data
			}
		}
	}
	if options.DebugLineStr == nil {
		if section := elfFile.Section(".debug_line_str"); section != nil {
			if data, dataErr := section.Data(); dataErr == nil {
				options.DebugLineStr = data
			}
		}
	}
	options.CompilationDirectoryByOffset = compilationDirectories(elfFile)

	report := ParseBytesWithOptions(lineData, options)
	report.Format = "elf-debug-line/v1"
	return report, reportError(report)
}

func compilationDirectories(elfFile *elf.File) map[int64]string {
	dwarfData, err := elfFile.DWARF()
	if err != nil || dwarfData == nil {
		return nil
	}
	directories := make(map[int64]string)
	reader := dwarfData.Reader()
	for {
		entry, err := reader.Next()
		if err != nil || entry == nil {
			break
		}
		if entry.Tag != stddwarf.TagCompileUnit {
			continue
		}
		statementOffset, ok := entry.Val(stddwarf.AttrStmtList).(int64)
		if !ok {
			continue
		}
		compilationDirectory, ok := entry.Val(stddwarf.AttrCompDir).(string)
		if ok {
			directories[statementOffset] = compilationDirectory
		}
	}
	return directories
}
