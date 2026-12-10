package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"strings"

	"github.com/feedback/promqlparse/promql"
)

type responseEnvelope struct {
	OK     bool               `json:"ok"`
	Result *promql.Result     `json:"result,omitempty"`
	Error  *promql.ParseError `json:"error,omitempty"`
}

func main() {
	os.Exit(run(os.Args[1:], os.Stdin, os.Stdout, os.Stderr))
}

func run(args []string, stdin io.Reader, stdout, stderr io.Writer) int {
	flags := flag.NewFlagSet("promqlparse", flag.ContinueOnError)
	flags.SetOutput(stderr)
	queryFlag := flags.String("query", "", "PromQL query to parse")
	includeTokens := flags.Bool("tokens", true, "include lexical markers in JSON output")
	readStdin := flags.Bool("stdin", false, "read the complete query from standard input")
	if err := flags.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}

	query := *queryFlag
	if query == "" && flags.NArg() > 0 {
		query = strings.Join(flags.Args(), " ")
	}
	if query == "" || *readStdin {
		data, err := io.ReadAll(stdin)
		if err != nil {
			fmt.Fprintf(stderr, "read stdin: %v\n", err)
			return 2
		}
		query = string(data)
	}

	result, err := promql.Parse(query)
	encoder := json.NewEncoder(stdout)
	encoder.SetIndent("", "  ")
	if err != nil {
		var parseErr *promql.ParseError
		if errors.As(err, &parseErr) {
			_ = encoder.Encode(responseEnvelope{OK: false, Error: parseErr})
			fmt.Fprintln(stderr, parseErr.Error())
			return 2
		}
		fmt.Fprintf(stderr, "internal error: %v\n", err)
		return 1
	}
	if !*includeTokens {
		result.Tokens = nil
	}
	if err := encoder.Encode(responseEnvelope{OK: true, Result: result}); err != nil {
		fmt.Fprintf(stderr, "encode result: %v\n", err)
		return 1
	}
	return 0
}
