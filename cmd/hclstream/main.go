package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"

	"github.com/feedback/hclstream"
)

func main() {
	os.Exit(run(os.Args[1:]))
}

func run(args []string) int {
	if len(args) == 0 {
		usage()
		return 2
	}
	switch args[0] {
	case "parse":
		return parseCommand(args[1:])
	case "bench":
		return benchCommand(args[1:])
	case "version":
		fmt.Println("hclstream 1.0.0")
		return 0
	case "-h", "--help", "help":
		usage()
		return 0
	default:
		fmt.Fprintf(os.Stderr, "unknown command %q\n", args[0])
		usage()
		return 2
	}
}

func usage() {
	fmt.Fprintln(os.Stderr, "usage: hclstream parse <file> [--compact]")
	fmt.Fprintln(os.Stderr, "       hclstream bench [--blocks N] [--rounds N] [--chunk-size N]")
}

func parseCommand(args []string) int {
	flags := flag.NewFlagSet("parse", flag.ContinueOnError)
	compact := flags.Bool("compact", false, "emit compact JSON")
	if err := flags.Parse(args); err != nil {
		return 2
	}
	if flags.NArg() != 1 {
		fmt.Fprintln(os.Stderr, "parse requires exactly one file path")
		return 2
	}
	data, err := os.ReadFile(flags.Arg(0))
	if err != nil {
		fmt.Fprintf(os.Stderr, "read file: %v\n", err)
		return 2
	}
	file, err := hclstream.Parse(data)
	if err != nil {
		payload, _ := json.MarshalIndent(map[string]any{"error": err.Error()}, "", "  ")
		fmt.Fprintln(os.Stderr, string(payload))
		return 1
	}
	var output []byte
	if *compact {
		output, err = json.Marshal(file)
	} else {
		output, err = json.MarshalIndent(file, "", "  ")
	}
	if err != nil {
		fmt.Fprintf(os.Stderr, "marshal AST: %v\n", err)
		return 2
	}
	fmt.Println(string(output))
	return 0
}

func writeJSON(value any) {
	data, err := json.MarshalIndent(value, "", "  ")
	if err != nil {
		fmt.Fprintf(os.Stderr, "marshal report: %v\n", err)
		os.Exit(2)
	}
	fmt.Println(string(data))
}
