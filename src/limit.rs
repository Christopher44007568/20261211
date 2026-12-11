use num_bigint::{BigInt, BigUint};

use crate::error::ModpowError;

/// Bit-length limits applied to every request before any arithmetic runs.
///
/// Bounding operand size is what turns "arbitrarily large" inputs into a
/// deterministic [`ModpowError::Overflow`] instead of unbounded memory growth.
/// The defaults are deliberately generous; tests use tight limits to exercise
/// the overflow path deterministically.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    /// Maximum bit length of the base magnitude.
    pub base_bits: u64,
    /// Maximum bit length of the modulus magnitude.
    pub modulus_bits: u64,
    /// Maximum bit length of `|exponent|` (sign is handled separately).
    pub exponent_bits: u64,
}

impl Default for Limits {
    fn default() -> Self {
        // 16 Ki operands / 8 Ki exponents: far beyond ordinary needs while
        // still bounding work per request.
        Self {
            base_bits: 16_384,
            modulus_bits: 16_384,
            exponent_bits: 8_192,
        }
    }
}

impl Limits {
    /// A permissive set of limits; equivalent to [`Limits::default`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Build custom limits, each argument measured in bits. Panic-free: a zero
    /// limit simply means the corresponding operand must be zero.
    #[must_use]
    pub const fn custom(base_bits: u64, modulus_bits: u64, exponent_bits: u64) -> Self {
        Self {
            base_bits,
            modulus_bits,
            exponent_bits,
        }
    }

    /// Validate one unsigned magnitude against `limit`.
    fn check_unsigned(value: &BigUint, field: &'static str, limit: u64) -> Result<(), ModpowError> {
        let bits = value.bits();
        if bits > limit {
            Err(ModpowError::Overflow { field, bits, limit })
        } else {
            Ok(())
        }
    }

    /// Validate all three operands of a request before computation.
    ///
    /// The exponent is checked on its magnitude so negative and positive
    /// exponents receive identical treatment.
    pub fn check(
        &self,
        base: &BigInt,
        exponent: &BigInt,
        modulus: &BigInt,
    ) -> Result<(), ModpowError> {
        Self::check_unsigned(base.magnitude(), "base", self.base_bits)?;
        Self::check_unsigned(exponent.magnitude(), "exponent", self.exponent_bits)?;
        Self::check_unsigned(modulus.magnitude(), "modulus", self.modulus_bits)
    }
}
