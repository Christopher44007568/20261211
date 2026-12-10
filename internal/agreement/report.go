package agreement

import (
	"fmt"
	"sort"
)

func buildReport(cfg Config, counts Counts, identityEntries, contentEntries int, states []*pairState) Report {
	n := len(states)
	counts.ValidPairs = n

	report := Report{
		SchemaVersion: SchemaVersion,
		Status:        "complete",
		Formula: Formula{
			Difference:    "d_i = B_canonical - A_canonical",
			MeanBias:      "mean(d_i)",
			Spread:        fmt.Sprintf("sample standard deviation with ddof=%d", cfg.DDOF),
			LimitFactor:   cfg.Z,
			Confidence:    fmt.Sprintf("two-sided normal agreement limits using z=%g", cfg.Z),
			Comparison:    "outlier when d < lower or d > upper; equality is inside",
			Deduplication: "stable ID when supplied; canonical (A,B) bit key otherwise; repeated pair counts once",
		},
		Counts:     counts,
		OutlierIDs: []string{},
		Outliers:   []Outlier{},
		State: StateMetrics{
			UniquePairs:     n,
			IdentityEntries: identityEntries,
			ContentEntries:  contentEntries,
		},
		Config: ConfigReport{
			Z:                 cfg.Z,
			DDOF:              cfg.DDOF,
			AllowUnknownUnits: cfg.AllowUnknownUnits,
			UnitFactors:       cfg.UnitFactors,
		},
	}

	if n == 0 {
		report.Status = "empty"
		report.SpreadKind = "undefined_without_pairs"
		report.State.DifferenceBuckets = 0
		return report
	}

	differences := make([]float64, n)
	distinct := make(map[float64]struct{}, n)
	for i, state := range states {
		differences[i] = state.difference
		distinct[state.difference] = struct{}{}
	}

	report.DistinctDifferences = len(distinct)
	report.State.DistinctDifferences = len(distinct)
	report.State.DifferenceBuckets = len(distinct)

	mean, spread := exactMeanAndSD(differences, cfg.DDOF)
	report.MeanBias = &mean

	if n == 1 || (cfg.DDOF == 1 && n < 2) {
		report.Status = "insufficient_for_limits"
		report.SpreadKind = "undefined_requires_two_pairs"
		return report
	}

	report.DifferenceSpread = &spread
	if cfg.DDOF == 0 {
		report.SpreadKind = "population_sd_ddof_0"
	} else {
		report.SpreadKind = "sample_sd_ddof_1"
	}

	halfWidth := cfg.Z * spread
	lower := mean - halfWidth
	upper := mean + halfWidth
	report.Limits = &Limits{
		Lower:     lower,
		Center:    mean,
		Upper:     upper,
		HalfWidth: halfWidth,
		Z:         cfg.Z,
	}

	for _, state := range states {
		var side string
		var excess float64
		switch {
		case state.difference < lower:
			side = "lower"
			excess = state.difference - lower
		case state.difference > upper:
			side = "upper"
			excess = state.difference - upper
		default:
			continue
		}

		report.Outliers = append(report.Outliers, Outlier{
			ID:         state.id,
			A:          state.a,
			B:          state.b,
			Difference: state.difference,
			Side:       side,
			Excess:     excess,
		})
	}

	sort.Slice(report.Outliers, func(i, j int) bool {
		left := report.Outliers[i]
		right := report.Outliers[j]
		if left.Difference != right.Difference {
			return left.Difference < right.Difference
		}
		return left.ID < right.ID
	})

	report.OutlierCount = len(report.Outliers)
	report.OutlierIDs = make([]string, 0, report.OutlierCount)
	for _, outlier := range report.Outliers {
		report.OutlierIDs = append(report.OutlierIDs, outlier.ID)
	}

	if report.OutlierCount == 0 {
		report.OutlierIDs = []string{}
		report.Outliers = []Outlier{}
	}
	return report
}
