package agreement

import (
	"math/big"
)

// exactMeanAndSD computes the mean and sample/population SD from the float64
// differences. The float64 inputs are treated as exact binary values and the
// sums are accumulated with arbitrary-precision rationals. This makes the
// final summary independent of map iteration and shard arrival order.
func exactMeanAndSD(differences []float64, ddof int) (float64, float64) {
	n := int64(len(differences))
	sum := new(big.Rat)
	sumSquares := new(big.Rat)

	for _, difference := range differences {
		value := new(big.Rat).SetFloat64(difference)
		sum.Add(sum, value)
		square := new(big.Rat).Mul(value, value)
		sumSquares.Add(sumSquares, square)
	}

	count := big.NewRat(n, 1)
	meanRat := new(big.Rat).Quo(sum, count)
	mean, _ := meanRat.Float64()

	if n < 2 {
		return mean, 0
	}

	// SSD = sum(d^2) - sum(d)^2 / n, evaluated exactly before conversion.
	sumSquared := new(big.Rat).Mul(sum, sum)
	correction := new(big.Rat).Quo(sumSquared, count)
	ssd := new(big.Rat).Sub(sumSquares, correction)

	denominator := big.NewRat(n-int64(ddof), 1)
	variance := new(big.Rat).Quo(ssd, denominator)
	if variance.Sign() < 0 {
		variance.SetInt64(0)
	}
	return mean, sqrtRat(variance)
}

func sqrtRat(value *big.Rat) float64 {
	highPrecision := new(big.Float).SetPrec(128).SetRat(value)
	root := new(big.Float).Sqrt(highPrecision)
	result, _ := root.Float64()
	return result
}
