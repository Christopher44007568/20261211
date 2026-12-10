package main

import (
	"flag"
	"reflect"
	"testing"
)

func TestParseInterspersedFlags(t *testing.T) {
	flags := flag.NewFlagSet("test", flag.ContinueOnError)
	output := flags.String("output", "", "output path")
	verbose := flags.Bool("verbose", false, "verbose")
	var factors repeatableStringFlag
	flags.Var(&factors, "unit-factor", "repeatable factor")

	paths, err := parseInterspersedFlags(flags, []string{
		"input.jsonl",
		"--output", "report.json",
		"--verbose",
		"--unit-factor=mm=0.001",
		"--unit-factor", "cm=0.01",
		"extra.csv",
	})
	if err != nil {
		t.Fatalf("parseInterspersedFlags returned error: %v", err)
	}

	wantPaths := []string{"input.jsonl", "extra.csv"}
	if !reflect.DeepEqual(paths, wantPaths) {
		t.Fatalf("paths = %#v, want %#v", paths, wantPaths)
	}
	if *output != "report.json" {
		t.Fatalf("output = %q, want report.json", *output)
	}
	if !*verbose {
		t.Fatal("boolean flag after positional path was not parsed")
	}
	wantFactors := []string{"mm=0.001", "cm=0.01"}
	if !reflect.DeepEqual([]string(factors), wantFactors) {
		t.Fatalf("factors = %#v, want %#v", factors, wantFactors)
	}
}

func TestParseInterspersedFlagsRejectsUnknown(t *testing.T) {
	flags := flag.NewFlagSet("test", flag.ContinueOnError)
	if _, err := parseInterspersedFlags(flags, []string{"input.jsonl", "--unknown"}); err == nil {
		t.Fatal("expected unknown flag error")
	}
}
