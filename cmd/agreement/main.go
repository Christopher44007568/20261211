package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"strconv"
	"strings"

	"measurementagreement/internal/agreement"
	"measurementagreement/internal/benchmark"
)

func main() {
	if err := run(os.Args[1:]); err != nil {
		fmt.Fprintf(os.Stderr, "agreement: %v\n", err)
		os.Exit(2)
	}
}

func run(args []string) error {
	if len(args) == 0 {
		return runAnalyze(nil)
	}

	switch args[0] {
	case "-h", "--help", "help":
		printUsage(os.Stdout)
		return nil
	case "analyze":
		return runAnalyze(args[1:])
	case "bench":
		return runBench(args[1:])
	default:
		if strings.HasPrefix(args[0], "-") {
			return runAnalyze(args)
		}
		return runAnalyze(args)
	}
}

func printUsage(writer io.Writer) {
	fmt.Fprint(writer, `measurement agreement assessment

Usage:
  agreement analyze [options] [input-file ...]
  agreement bench [options]
  agreement help

Analyze reads JSONL/NDJSON/JSON or CSV/TSV files. With no input file it reads
standard input. Each complete record contributes one stable pair. Records with
a null or missing A/B coordinate are counted as one-sided missing and excluded.

Common analyze options:
  --format=auto|jsonl|json|csv|tsv        Input format (default auto)
  --delimiter=,                           CSV delimiter (use \t for TSV)
  --output=report.json                    Write JSON report instead of stdout
  --outliers-output=outliers.json         Write the outlier array separately
  --z=1.96                                Normal limit multiplier
  --confidence=0.95                       Set z from the two-sided normal quantile
  --ddof=1                                Difference SD degrees of freedom
  --allow-unknown-units                   Treat unknown units as factor 1
  --unit-factor=mm=0.001                  Add/override a unit conversion factor

Bench options:
  --pairs=1000000                         Pairs per measured run
  --runs=3                                Measured runs
  --warmup=1                              Warmup runs
  --distinct=0                            Distinct difference buckets (0 = unique)
  --report=benchmark.json                 Write benchmark JSON
  --gate-min-rate=1000000                 Fail if median throughput is below rate

Record fields accept common aliases such as id/sample_id, a/method_a/reference,
b/method_b/test, and a_unit/unit_a.
`)
}

type repeatableStringFlag []string

func (f *repeatableStringFlag) String() string { return strings.Join(*f, ",") }
func (f *repeatableStringFlag) Set(value string) error {
	*f = append(*f, value)
	return nil
}

func runAnalyze(args []string) error {
	flags := flag.NewFlagSet("analyze", flag.ContinueOnError)
	flags.SetOutput(os.Stderr)
	flags.Usage = func() { printUsage(os.Stderr) }

	format := flags.String("format", "auto", "input format")
	delimiterText := flags.String("delimiter", "", "CSV delimiter")
	outputPath := flags.String("output", "", "report output path")
	outliersPath := flags.String("outliers-output", "", "outlier array output path")
	z := flags.Float64("z", agreement.DefaultZ, "limit multiplier")
	confidence := flags.Float64("confidence", 0, "two-sided confidence level")
	ddof := flags.Int("ddof", 1, "standard deviation degrees of freedom")
	allowUnknownUnits := flags.Bool("allow-unknown-units", false, "allow unknown units")
	var unitFactors repeatableStringFlag
	flags.Var(&unitFactors, "unit-factor", "unit=factor conversion, repeatable")

	paths, err := parseInterspersedFlags(flags, args)
	if err != nil {
		return err
	}

	cfg := agreement.DefaultConfig()
	if *confidence > 0 && *confidence < 1 {
		*z = math.Sqrt(2) * math.Erfinv(2*(*confidence)-1)
	}
	cfg.Z = *z
	cfg.DDOF = *ddof
	cfg.AllowUnknownUnits = *allowUnknownUnits
	cfg.UnitFactors = agreement.DefaultUnitFactors()
	for _, specification := range unitFactors {
		unit, factorText, found := strings.Cut(specification, "=")
		if !found {
			return fmt.Errorf("invalid --unit-factor %q, expected unit=factor", specification)
		}
		factor, err := strconv.ParseFloat(strings.TrimSpace(factorText), 64)
		if err != nil {
			return fmt.Errorf("invalid factor in --unit-factor %q: %w", specification, err)
		}
		cfg.UnitFactors[strings.ToLower(strings.TrimSpace(unit))] = factor
	}

	evaluator := agreement.NewEvaluator(cfg)
	delimiter, err := parseDelimiter(*delimiterText)
	if err != nil {
		return err
	}

	if len(paths) == 0 {
		formatName, detectedDelimiter := agreement.FormatForPath("<stdin>", *format)
		if delimiter != 0 {
			detectedDelimiter = delimiter
		}
		if err := processReader(os.Stdin, formatName, detectedDelimiter, evaluator); err != nil {
			return err
		}
	} else {
		for _, path := range paths {
			file, err := os.Open(path)
			if err != nil {
				return err
			}
			formatName, detectedDelimiter := agreement.FormatForPath(path, *format)
			if delimiter != 0 {
				detectedDelimiter = delimiter
			}
			err = processReader(file, formatName, detectedDelimiter, evaluator)
			closeErr := file.Close()
			if err != nil {
				return fmt.Errorf("input %s: %w", path, err)
			}
			if closeErr != nil {
				return closeErr
			}
		}
	}

	report := evaluator.Result()
	data, err := json.MarshalIndent(report, "", "  ")
	if err != nil {
		return err
	}
	data = append(data, '\n')

	if *outputPath != "" {
		if err := os.WriteFile(*outputPath, data, 0o644); err != nil {
			return err
		}
		fmt.Fprintf(os.Stderr, "wrote report for %d unique pairs and %d outliers to %s\n",
			report.Counts.ValidPairs, report.OutlierCount, *outputPath)
	} else {
		if _, err := os.Stdout.Write(data); err != nil {
			return err
		}
	}

	if *outliersPath != "" {
		outlierData, err := json.MarshalIndent(report.Outliers, "", "  ")
		if err != nil {
			return err
		}
		outlierData = append(outlierData, '\n')
		if err := os.WriteFile(*outliersPath, outlierData, 0o644); err != nil {
			return err
		}
	}
	return nil
}

func processReader(reader io.Reader, format string, delimiter rune, evaluator *agreement.Evaluator) error {
	return agreement.ParseReader(reader, format, delimiter, func(record agreement.Record) error {
		return evaluator.AddRecord(record)
	})
}

func parseDelimiter(value string) (rune, error) {
	if value == "" {
		return 0, nil
	}
	if value == `\t` {
		return '\t', nil
	}
	runes := []rune(value)
	if len(runes) != 1 {
		return 0, fmt.Errorf("delimiter must be one character or \\t, got %q", value)
	}
	return runes[0], nil
}

func runBench(args []string) error {
	flags := flag.NewFlagSet("bench", flag.ContinueOnError)
	flags.SetOutput(os.Stderr)
	flags.Usage = func() { printUsage(os.Stderr) }

	pairs := flags.Int64("pairs", 1_000_000, "pairs per run")
	runs := flags.Int("runs", 3, "measured runs")
	warmup := flags.Int("warmup", 1, "warmup runs")
	distinct := flags.Int64("distinct", 0, "distinct difference buckets")
	seed := flags.Uint64("seed", 50033, "deterministic workload seed")
	reportPath := flags.String("report", "", "JSON report path")
	gateRate := flags.Float64("gate-min-rate", 0, "minimum median pairs/second")

	_, err := parseInterspersedFlags(flags, args)
	if err != nil {
		return err
	}

	report := benchmark.Run(benchmark.Options{
		Pairs:      *pairs,
		Runs:       *runs,
		Warmup:     *warmup,
		Distinct:   *distinct,
		Seed:       *seed,
		GateRate:   *gateRate,
		ReportPath: *reportPath,
	})
	if err := report.WriteJSON(*reportPath); err != nil {
		return err
	}

	fmt.Fprintf(os.Stderr, "benchmark median=%.0f pairs/s best=%.0f worst=%.0f rss=%d bytes\n",
		report.MedianPairsPerSecond, report.BestPairsPerSecond, report.WorstPairsPerSecond, report.MedianStateRSSBytes)
	if !report.OK {
		return fmt.Errorf("throughput gate failed: median %.0f < %.0f pairs/s", report.MedianPairsPerSecond, *gateRate)
	}
	return nil
}

// parseInterspersedFlags extracts flags from anywhere in argv while preserving
// positional input paths. The standard flag package stops at the first
// positional argument, which would make `agreement input.jsonl --output x.json`
// fail.
func parseInterspersedFlags(flags *flag.FlagSet, args []string) ([]string, error) {
	var flagArguments []string
	var positional []string

	for index := 0; index < len(args); index++ {
		arg := args[index]
		if arg == "--" {
			positional = append(positional, args[index+1:]...)
			break
		}
		if strings.HasPrefix(arg, "--") {
			body := strings.TrimPrefix(arg, "--")
			name, _, hasEquals := strings.Cut(body, "=")
			flagArguments = append(flagArguments, arg)

			defined := flags.Lookup(name)
			if defined == nil {
				return nil, fmt.Errorf("unknown flag --%s", name)
			}
			if !hasEquals && !flagValueIsBool(defined.Value) {
				if index+1 >= len(args) {
					return nil, fmt.Errorf("flag --%s requires a value", name)
				}
				index++
				flagArguments = append(flagArguments, args[index])
			}
			continue
		}
		if strings.HasPrefix(arg, "-") && arg != "-" {
			// The CLI currently exposes only long flags; pass short-form
			// tokens through to flag for compatibility and error handling.
			flagArguments = append(flagArguments, arg)
			continue
		}
		positional = append(positional, arg)
	}

	if err := flags.Parse(flagArguments); err != nil {
		return nil, err
	}
	if extra := flags.Args(); len(extra) > 0 {
		positional = append(positional, extra...)
	}
	return positional, nil
}

type boolFlagValue interface {
	IsBoolFlag() bool
}

func flagValueIsBool(value flag.Value) bool {
	boolValue, ok := value.(boolFlagValue)
	return ok && boolValue.IsBoolFlag()
}
