package machoslice

import "encoding/json"

// MarshalJSONReport returns the stable indented JSON representation used by
// the command-line interface and acceptance artifacts.
func MarshalJSONReport(report *Report) ([]byte, error) {
	return json.MarshalIndent(report, "", "  ")
}
