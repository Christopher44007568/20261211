use std::fmt;

/// All failure modes for a single modular-exponentiation request.
///
/// Exactly three failure causes are modelled, matching the specification:
///
/// * [`ModpowError::Overflow`]      - an input operand exceeds the configured
///   bit-length limit.
/// * [`ModpowError::ZeroModulus`]   - the modulus is zero, so modular
///   reduction is undefined.
/// * [`ModpowError::NotInvertible`] - a negative exponent was supplied but the
///   base has no modular inverse (its greatest common divisor with the
///   modulus is greater than one).
///
/// Every failing request produces one of these errors and **no partial
/// result**: callers never receive a value alongside an error.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ModpowError {
    /// An operand's magnitude was larger than the configured limit.
    ///
    /// `field` names the offending operand, `bits` is its observed bit length
    /// and `limit` is the configured maximum.
    Overflow {
        field: &'static str,
        bits: u64,
        limit: u64,
    },

    /// The modulus evaluated to zero.
    ZeroModulus,

    /// Inverse required for a negative exponent does not exist.
    ///
    /// `gcd` is the greatest common divisor of the (reduced) base and the
    /// modulus, which is strictly greater than one and proves non-invertibility.
    NotInvertible { gcd: String },
}

impl ModpowError {
    /// Stable machine-readable code, useful for CLI output and assertions.
    #[must_use]
    pub fn code(&self) -> &'static str {
        match self {
            ModpowError::Overflow { .. } => "OVERFLOW",
            ModpowError::ZeroModulus => "ZERO_MODULUS",
            ModpowError::NotInvertible { .. } => "NOT_INVERTIBLE",
        }
    }
}

impl fmt::Display for ModpowError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ModpowError::Overflow { field, bits, limit } => write!(
                f,
                "overflow: {field} has {bits} bits but the limit is {limit} bits"
            ),
            ModpowError::ZeroModulus => {
                write!(f, "zero modulus: modular reduction by zero is undefined")
            }
            ModpowError::NotInvertible { gcd } => {
                write!(
                    f,
                    "not invertible: gcd(base, modulus) = {gcd} is greater than one"
                )
            }
        }
    }
}

impl std::error::Error for ModpowError {}
