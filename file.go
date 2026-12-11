package machoslice

import "os"

// ParseFile streams a file through ParseReader with 64 KiB chunks.
func ParseFile(path string) (*Report, error) {
	file, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer file.Close()
	return ParseReader(file, 64*1024)
}
