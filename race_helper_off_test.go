//go:build !race

package hclstream

func raceDetectorEnabled() bool { return false }
