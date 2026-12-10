package dwarfline

import "encoding/json"

type recordJSON struct {
	Record
	Kind           string `json:"kind"`
	File           string `json:"file"`
	DirectoryIndex int    `json:"directory_index,omitempty"`
	Path           string `json:"path"`
}

type reportJSON struct {
	Format        string       `json:"format"`
	Endian        string       `json:"endian"`
	Units         []*Unit      `json:"units"`
	Records       []recordJSON `json:"records"`
	Error         *ParseError  `json:"error,omitempty"`
	BytesConsumed int64        `json:"bytes_consumed"`
}

// MarshalJSON expands compact rows with the resolved source file fields used
// by the command-line JSON output and external consumers.
func (r Report) MarshalJSON() ([]byte, error) {
	output := reportJSON{
		Format:        r.Format,
		Endian:        r.Endian,
		Units:         r.Units,
		Records:       make([]recordJSON, len(r.Records)),
		Error:         r.Error,
		BytesConsumed: r.BytesConsumed,
	}
	for i, record := range r.Records {
		dto := recordJSON{
			Record: record,
			Kind:   record.Kind(),
			File:   r.SourceName(record),
			Path:   r.SourcePath(record),
		}
		if file := r.FileFor(record); file != nil {
			dto.DirectoryIndex = file.DirectoryIndex
		}
		output.Records[i] = dto
	}
	return json.Marshal(output)
}
