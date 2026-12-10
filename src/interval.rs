//! High-precision Clopper-Pearson binomial intervals.
//!
//! The incomplete beta functions use the continued-fraction evaluation from
//! Numerical Recipes. Bisection then inverts the beta CDF. The implementation
//! is deterministic and has no numerical library dependency.

/// Logarithm of the gamma function using the Lanczos approximation.
/// All beta parameters in this estimator are positive.
fn ln_gamma(value: f64) -> f64 {
    #[allow(clippy::excessive_precision)]
    const COEFFICIENTS: [f64; 9] = [
        0.999_999_999_999_809_93,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_13,
        -176.615_029_162_140_59,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_571_6e-6,
        1.505_632_735_149_311_6e-7,
    ];

    let z = value - 1.0;
    let mut series = COEFFICIENTS[0];
    for (index, coefficient) in COEFFICIENTS.iter().skip(1).enumerate() {
        series += coefficient / (z + (index + 1) as f64);
    }

    let t = z + 7.5;
    let log_sqrt_two_pi = std::f64::consts::TAU.ln() * 0.5;
    (z + 0.5) * t.ln() - t + log_sqrt_two_pi + series.ln()
}

fn beta_continued_fraction(a: f64, b: f64, x: f64) -> f64 {
    const MAX_ITERATIONS: u32 = 250;
    const EPS: f64 = 3.0e-15;
    const FPMIN: f64 = 1.0e-300;

    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;

    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < FPMIN {
        d = FPMIN;
    }
    d = 1.0 / d;
    let mut h = d;

    for m in 1..=MAX_ITERATIONS {
        let m2 = 2.0 * m as f64;

        let numerator = m as f64 * (b - m as f64) * x;
        let denominator = (qam + m2) * (a + m2);
        let aa = numerator / denominator;

        d = 1.0 + aa * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        h *= d * c;

        let numerator = -(a + m as f64) * (qab + m as f64) * x;
        let denominator = (a + m2) * (qap + m2);
        let aa = numerator / denominator;

        d = 1.0 + aa * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        let delta = d * c;
        h *= delta;

        if (delta - 1.0).abs() < EPS {
            break;
        }
    }

    h
}

/// Regularized incomplete beta function I_x(a, b).
pub fn regularized_beta(a: f64, b: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    if a <= 0.0 || b <= 0.0 || !a.is_finite() || !b.is_finite() {
        return f64::NAN;
    }

    let log_beta = ln_gamma(a) + ln_gamma(b) - ln_gamma(a + b);
    let prefix = (-log_beta + a * x.ln() + b * (1.0 - x).ln()).exp();

    if x < (a + 1.0) / (a + b + 2.0) {
        prefix * beta_continued_fraction(a, b, x) / a
    } else {
        1.0 - prefix * beta_continued_fraction(b, a, 1.0 - x) / b
    }
    .clamp(0.0, 1.0)
}

/// Inverse of the regularized incomplete beta CDF.
pub fn beta_quantile(p: f64, a: f64, b: f64) -> f64 {
    if p <= 0.0 {
        return 0.0;
    }
    if p >= 1.0 {
        return 1.0;
    }

    let mut low = 0.0_f64;
    let mut high = 1.0_f64;
    for _ in 0..110 {
        let mid = (low + high) * 0.5;
        if regularized_beta(a, b, mid) < p {
            low = mid;
        } else {
            high = mid;
        }
    }
    (low + high) * 0.5
}

/// Clopper-Pearson interval for `successes / trials`.
pub fn clopper_pearson(successes: u64, trials: u64, confidence: f64) -> (f64, f64) {
    assert!(trials > 0, "cannot form an interval for zero trials");
    assert!(successes <= trials);
    let alpha = 1.0 - confidence;

    let low = if successes == 0 {
        0.0
    } else {
        beta_quantile(
            alpha * 0.5,
            successes as f64,
            (trials - successes + 1) as f64,
        )
    };

    let high = if successes == trials {
        1.0
    } else {
        beta_quantile(
            1.0 - alpha * 0.5,
            (successes + 1) as f64,
            (trials - successes) as f64,
        )
    };

    (low.min(high), low.max(high))
}

#[cfg(test)]
mod tests {
    use super::clopper_pearson;

    #[test]
    fn known_edge_intervals() {
        let (low, high) = clopper_pearson(0, 100, 0.95);
        assert_eq!(low, 0.0);
        assert!((high - 0.036_216_692_645_176_46).abs() < 1e-10);

        let (low, high) = clopper_pearson(100, 100, 0.95);
        assert_eq!(high, 1.0);
        assert!((low - 0.963_783_307_354_823_5).abs() < 1e-10);
    }

    #[test]
    fn central_interval_is_ordered() {
        let (low, high) = clopper_pearson(10, 100, 0.95);
        assert!(low > 0.04 && low < 0.06);
        assert!(high > 0.16 && high < 0.19);
        assert!(low < 0.10 && high > 0.10);
    }
}
