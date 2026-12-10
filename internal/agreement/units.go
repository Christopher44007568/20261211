package agreement

import (
	"strings"
	"unicode"
)

// DefaultUnitFactors maps common measurement units to a canonical base.
// The base for each dimension is represented by factor 1.
func DefaultUnitFactors() map[string]float64 {
	return map[string]float64{
		"": 1,

		// Length, canonical unit metre.
		"nm":     1e-9,
		"um":     1e-6,
		"µm":     1e-6,
		"μm":     1e-6,
		"mm":     1e-3,
		"cm":     1e-2,
		"dm":     1e-1,
		"m":      1,
		"km":     1e3,
		"in":     0.0254,
		"inch":   0.0254,
		"inches": 0.0254,
		"ft":     0.3048,
		"foot":   0.3048,
		"feet":   0.3048,
		"yd":     0.9144,
		"yard":   0.9144,
		"mi":     1609.344,
		"mile":   1609.344,

		// Mass, canonical unit gram.
		"ng":        1e-9,
		"ug":        1e-6,
		"µg":        1e-6,
		"μg":        1e-6,
		"mg":        1e-3,
		"g":         1,
		"gram":      1,
		"grams":     1,
		"kg":        1e3,
		"kilogram":  1e3,
		"kilograms": 1e3,
		"t":         1e6,
		"tonne":     1e6,
		"lb":        453.59237,
		"lbs":       453.59237,
		"pound":     453.59237,
		"pounds":    453.59237,
		"oz":        28.349523125,
		"ounce":     28.349523125,
		"ounces":    28.349523125,

		// Volume, canonical unit litre.
		"ul":         1e-6,
		"µl":         1e-6,
		"μl":         1e-6,
		"ml":         1e-3,
		"mliter":     1e-3,
		"milliliter": 1e-3,
		"millilitre": 1e-3,
		"dl":         1e-1,
		"l":          1,
		"litre":      1,
		"liter":      1,
		"litres":     1,
		"liters":     1,
		"cl":         1e-2,
		"hl":         100,
		"gal":        3.785411784,
		"gallon":     3.785411784,
		"gallons":    3.785411784,
		"qt":         0.946352946,
		"quart":      0.946352946,
		"pt":         0.473176473,
		"pint":       0.473176473,
		"fl oz":      0.0295735295625,
		"floz":       0.0295735295625,

		// Time, canonical unit second.
		"ns":      1e-9,
		"us":      1e-6,
		"µs":      1e-6,
		"μs":      1e-6,
		"ms":      1e-3,
		"s":       1,
		"sec":     1,
		"second":  1,
		"seconds": 1,
		"min":     60,
		"minute":  60,
		"minutes": 60,
		"h":       3600,
		"hr":      3600,
		"hour":    3600,
		"hours":   3600,
		"day":     86400,
		"days":    86400,

		// Pressure, canonical unit kilopascal.
		"pa":    1e-3,
		"kpa":   1,
		"mpa":   1000,
		"hpa":   0.1,
		"bar":   100,
		"mbar":  0.1,
		"atm":   101.325,
		"mmhg":  0.133322387415,
		"mm hg": 0.133322387415,
		"inhg":  3.386388666666667,
		"psi":   6.894757293168,

		// Percentage and dimensionless scales.
		"%":       0.01,
		"percent": 0.01,
		"ppt":     0.001,
		"ppm":     1e-6,
		"ppb":     1e-9,

		// Temperature transforms use the factor here plus the affine offset below.
		"c":          1,
		"°c":         1,
		"celsius":    1,
		"degc":       1,
		"f":          5.0 / 9.0,
		"°f":         5.0 / 9.0,
		"fahrenheit": 5.0 / 9.0,
		"degf":       5.0 / 9.0,
		"k":          1,
		"kelvin":     1,
	}
}

// DefaultUnitOffsets contains affine temperature conversions.
func DefaultUnitOffsets() map[string]float64 {
	return map[string]float64{
		"c":          0,
		"°c":         0,
		"celsius":    0,
		"degc":       0,
		"f":          -160.0 / 9.0,
		"°f":         -160.0 / 9.0,
		"fahrenheit": -160.0 / 9.0,
		"degf":       -160.0 / 9.0,
		"k":          -273.15,
		"kelvin":     -273.15,
	}
}

// UnitConverter converts incoming units to the configured canonical scale.
type UnitConverter struct {
	factors           map[string]float64
	offsets           map[string]float64
	allowUnknownUnits bool
}

func newUnitConverter(cfg Config) *UnitConverter {
	return &UnitConverter{
		factors:           cfg.UnitFactors,
		offsets:           cfg.UnitOffsets,
		allowUnknownUnits: cfg.AllowUnknownUnits,
	}
}

func normalizeUnit(unit string) string {
	unit = strings.ToLower(strings.TrimSpace(unit))
	unit = strings.ReplaceAll(unit, "μ", "u")
	unit = strings.ReplaceAll(unit, "µ", "u")
	unit = strings.ReplaceAll(unit, " ", "")
	var builder strings.Builder
	builder.Grow(len(unit))
	for _, r := range unit {
		if unicode.IsSpace(r) {
			continue
		}
		builder.WriteRune(r)
	}
	return builder.String()
}

func (c *UnitConverter) convert(value float64, unit string) (float64, error) {
	normalized := normalizeUnit(unit)
	if normalized == "" {
		return value, nil
	}
	factor, hasFactor := c.factors[normalized]
	offset, hasOffset := c.offsets[normalized]
	if !hasFactor && !hasOffset {
		if c.allowUnknownUnits {
			return value, nil
		}
		return 0, validationError("unknown unit %q; register its factor with --unit-factor or enable --allow-unknown-units", unit)
	}
	if !hasFactor {
		// Affine-only registry entry, such as a temperature scale.
		factor = 1
	}
	return value*factor + offset, nil
}
