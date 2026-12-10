package main

import (
	"flag"
	"fmt"
	"os"

	dwarfline "dwarfline"
)

func main() {
	units := flag.Int("units", 1, "number of concatenated DWARF line units")
	records := flag.Int("records", 1_000_000, "ordinary rows per unit")
	out := flag.String("out", "artifacts/generated.line", "output raw DWARF line stream")
	flag.Parse()
	data := dwarfline.GenerateLineWorkload(*units, *records)
	if err := os.MkdirAll(dirName(*out), 0o755); err != nil {
		fmt.Fprintln(os.Stderr, "dwarfgen:", err)
		os.Exit(1)
	}
	if err := os.WriteFile(*out, data, 0o644); err != nil {
		fmt.Fprintln(os.Stderr, "dwarfgen:", err)
		os.Exit(1)
	}
	fmt.Printf("wrote %s: %d bytes, %d units, %d rows per unit plus terminal rows\n",
		*out, len(data), *units, *records)
}

func dirName(path string) string {
	for i := len(path) - 1; i >= 0; i-- {
		if path[i] == '/' {
			if i == 0 {
				return "/"
			}
			return path[:i]
		}
	}
	return "."
}
