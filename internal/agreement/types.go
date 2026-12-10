package agreement

import (
	"errors"
	"fmt"
	"math"
)

// SchemaVersion identifies the report contract produced by this package.
const SchemaVersion = "1.0"

// DefaultZ is the conventional two-sided 95% Bland-Altman multiplier.
const DefaultZ = 1.96

// Config controls the statistical and input normalization contract.
type Config struct {
	// Z is the multiplier for the difference standard deviation.
	// The conventional 95% limit uses 1.96.
	Z float64

	// DDOF is the degrees-of-freedom correction for the difference spread.
	// Bland-Altman agreement reports normally use sample SD, DDOF=1.
	DDOF int

	// AllowUnknownUnits treats an unregistered unit as a multiplicative
	// factor of 1 instead of rejecting the record.
	AllowUnknownUnits bool

	// UnitFactors maps a normalized unit name to its multiplicative factor
	// relative to the registry's canonical base unit.
	UnitFactors map[string]float64

	// UnitOffsets maps affine units such as temperature to their offset.
	// Conversion is canonical = value*factor + offset.
	UnitOffsets map[string]float64
}

// DefaultConfig returns the standard Bland-Altman configuration.
func DefaultConfig() Config {
	return Config{
		Z:           DefaultZ,
		DDOF:        1,
		UnitFactors: DefaultUnitFactors(),
		UnitOffsets: DefaultUnitOffsets(),
	}
}

func (c Config) withDefaults() Config {
	if c.Z == 0 {
		c.Z = DefaultZ
	}
	if c.DDOF != 0 && c.DDOF != 1 {
		c.DDOF = 1
	}
	if len(c.UnitFactors) == 0 {
		c.UnitFactors = DefaultUnitFactors()
	} else {
		merged := DefaultUnitFactors()
		for unit, factor := range c.UnitFactors {
			merged[normalizeUnit(unit)] = factor
		}
		c.UnitFactors = merged
	}
	if len(c.UnitOffsets) == 0 {
		c.UnitOffsets = DefaultUnitOffsets()
	} else {
		merged := DefaultUnitOffsets()
		for unit, offset := range c.UnitOffsets {
			merged[normalizeUnit(unit)] = offset
		}
		c.UnitOffsets = merged
	}
	return c
}

// Record is one incoming observation. Nil coordinate means that the
// corresponding method has a one-sided missing value.
type Record struct {
	ID    string   `json:"id,omitempty"`
	A     *float64 `json:"a,omitempty"`
	B     *float64 `json:"b,omitempty"`
	AUnit string   `json:"a_unit,omitempty"`
	BUnit string   `json:"b_unit,omitempty"`
}

// Pair is a complete pair after parsing and unit normalization.
type Pair struct {
	ID    string
	A     float64
	B     float64
	AUnit string
	BUnit string
}

// Limits contains the two agreement limits in canonical units.
type Limits struct {
	Lower     float64 `json:"lower"`
	Center    float64 `json:"center"`
	Upper     float64 `json:"upper"`
	HalfWidth float64 `json:"half_width"`
	Z         float64 `json:"z"`
}

// Outlier describes one unique pair outside the agreement limits.
type Outlier struct {
	ID         string  `json:"id"`
	A          float64 `json:"a"`
	B          float64 `json:"b"`
	Difference float64 `json:"difference"`
	Side       string  `json:"side"`
	Excess     float64 `json:"excess"`
}

// Counts summarizes ingestion and deduplication.
type Counts struct {
	InputRecords          int64 `json:"input_records"`
	MissingOneSided       int64 `json:"missing_one_sided"`
	DuplicateObservations int64 `json:"duplicate_observations"`
	ValidPairs            int   `json:"valid_pairs"`
}

// StateMetrics describes retained identity and difference indexes.
type StateMetrics struct {
	UniquePairs         int `json:"unique_pairs"`
	IdentityEntries     int `json:"identity_entries"`
	ContentEntries      int `json:"content_entries"`
	DistinctDifferences int `json:"distinct_differences"`
	DifferenceBuckets   int `json:"difference_buckets"`
}

// ConfigReport is the deterministic configuration echoed in reports.
type ConfigReport struct {
	Z                 float64            `json:"z"`
	DDOF              int                `json:"ddof"`
	AllowUnknownUnits bool               `json:"allow_unknown_units"`
	UnitFactors       map[string]float64 `json:"unit_factors,omitempty"`
}

// Report is the complete consistency assessment.
type Report struct {
	SchemaVersion       string       `json:"schema_version"`
	Status              string       `json:"status"`
	Formula             Formula      `json:"formula"`
	Counts              Counts       `json:"counts"`
	MeanBias            *float64     `json:"mean_bias"`
	DifferenceSpread    *float64     `json:"difference_spread"`
	SpreadKind          string       `json:"spread_kind"`
	Limits              *Limits      `json:"limits"`
	OutlierCount        int          `json:"outlier_count"`
	OutlierIDs          []string     `json:"outlier_ids"`
	Outliers            []Outlier    `json:"outliers"`
	DistinctDifferences int          `json:"distinct_differences"`
	State               StateMetrics `json:"state"`
	Config              ConfigReport `json:"config"`
}

// Formula documents the exact statistical convention used by the report.
type Formula struct {
	Difference    string  `json:"difference"`
	MeanBias      string  `json:"mean_bias"`
	Spread        string  `json:"spread"`
	LimitFactor   float64 `json:"limit_factor"`
	Confidence    string  `json:"confidence"`
	Comparison    string  `json:"comparison"`
	Deduplication string  `json:"deduplication"`
}

// ValidationError marks malformed or inconsistent input that must not be
// silently repaired by zero filling or filtering.
type ValidationError struct {
	Message string
}

func (e *ValidationError) Error() string { return e.Message }

func validationError(format string, args ...any) error {
	return &ValidationError{Message: fmt.Sprintf(format, args...)}
}

var (
	// ErrEmpty is returned by helpers that require at least one pair.
	ErrEmpty = errors.New("at least one complete pair is required")
	// ErrNeedTwoPairs is returned when sample SD cannot be estimated.
	ErrNeedTwoPairs = errors.New("at least two complete pairs are required for sample spread and limits")
)

func finiteFloat(value float64) bool {
	return !math.IsNaN(value) && !math.IsInf(value, 0)
}
