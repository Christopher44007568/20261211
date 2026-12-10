package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"strings"

	dwarfline "dwarfline"
)

func main() {
	if err := run(os.Args[1:]); err != nil {
		fmt.Fprintln(os.Stderr, "dwarfline:", err)
		os.Exit(1)
	}
}

func run(args []string) error {
	flags := flag.NewFlagSet("dwarfline", flag.ContinueOnError)
	flags.SetOutput(os.Stderr)
	format := flags.String("format", "json", "output format: json or text")
	pretty := flags.Bool("pretty", true, "indent JSON output")
	allowUnresolved := flags.Bool("allow-unresolved-references", false, "continue when file/directory indices are out of range")
	if err := flags.Parse(args); err != nil {
		return err
	}

	path := flags.Arg(0)
	if path == "" {
		path = "-"
	}

	var report *dwarfline.Report
	var err error
	options := dwarfline.Options{AllowUnresolvedReferences: *allowUnresolved}
	if path == "-" {
		report = dwarfline.ParseReaderWithOptions(os.Stdin, options)
		err = report.Error
	} else {
		report, err = dwarfline.ParseFileWithOptions(path, options)
	}
	if report == nil {
		return err
	}

	switch strings.ToLower(*format) {
	case "json":
		encoder := json.NewEncoder(os.Stdout)
		if *pretty {
			encoder.SetIndent("", "  ")
		}
		if encodeErr := encoder.Encode(report); encodeErr != nil {
			return encodeErr
		}
	case "text":
		printText(report)
	default:
		return fmt.Errorf("unknown format %q", *format)
	}

	if report.Error != nil {
		fmt.Fprintf(os.Stderr, "%s\n", report.Error.Error())
		os.Exit(2)
	}
	return nil
}

func printText(report *dwarfline.Report) {
	for _, unit := range report.Units {
		fmt.Printf("CU %d offset=%d version=%d address_size=%d files=%d directories=%d records=%d\n",
			unit.Index, unit.Offset, unit.Version, unit.AddressSize, len(unit.Files), len(unit.Directories), unit.RecordCount)
		for _, file := range unit.Files {
			if file == nil {
				continue
			}
			fmt.Printf("  file %d dir=%d %s -> %s\n", file.Index, file.DirectoryIndex, file.Name, file.Path)
		}
	}
	for _, record := range report.Records {
		kind := record.Kind()
		fmt.Printf("%-3s cu=%d seq=%d off=%d addr=0x%016x line=%d col=%d file=%d %s%s\n",
			kind, record.Unit, record.Sequence, record.Offset, record.Address,
			record.Line, record.Column, record.FileIndex, report.SourceName(record),
			flagSuffix(record))
	}
}

func flagSuffix(record dwarfline.Record) string {
	var parts []string
	if record.IsStatement {
		parts = append(parts, "stmt")
	}
	if record.BasicBlock {
		parts = append(parts, "bb")
	}
	if record.PrologueEnd {
		parts = append(parts, "prologue")
	}
	if record.EpilogueBegin {
		parts = append(parts, "epilogue")
	}
	if record.Discriminator != 0 {
		parts = append(parts, fmt.Sprintf("disc=%d", record.Discriminator))
	}
	if len(parts) == 0 {
		return ""
	}
	return " [" + strings.Join(parts, ",") + "]"
}
