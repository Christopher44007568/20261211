use std::fmt;

use num_bigint::BigInt;

use crate::error::ModpowError;

/// One modular-exponentiation request: compute `base^exponent mod modulus`.
///
/// All three operands are arbitrary-precision signed integers. The modulus
/// sign is normalised (its magnitude is used) at decode time, while a zero
/// modulus is preserved so it can be reported as
/// [`ModpowError::ZeroModulus`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Request {
    pub base: BigInt,
    pub exponent: BigInt,
    pub modulus: BigInt,
}

impl Request {
    #[must_use]
    pub fn new(base: BigInt, exponent: BigInt, modulus: BigInt) -> Self {
        Self {
            base,
            exponent,
            modulus,
        }
    }
}

/// The cache key for a normalised request.
///
/// Normalisation guarantees semantic equivalence implies key equality:
/// the base is reduced modulo the modulus, the modulus is stored by
/// magnitude, and the exponent keeps its sign and full magnitude. The key is
/// hashable because `num-bigint` implements [`std::hash::Hash`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CacheKey {
    pub reduced_base: num_bigint::BigUint,
    pub exponent: BigInt,
    pub modulus: num_bigint::BigUint,
}

/// Outcome for a single request within a batch.
///
/// A failure carries the error alone — there is never a partial result value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Entry {
    Ok(num_bigint::BigUint),
    Err(ModpowError),
}

impl Entry {
    #[must_use]
    pub fn is_ok(&self) -> bool {
        matches!(self, Entry::Ok(_))
    }

    #[must_use]
    pub fn is_err(&self) -> bool {
        !self.is_ok()
    }

    /// Reference to the residue, if present.
    #[must_use]
    pub fn value(&self) -> Option<&num_bigint::BigUint> {
        match self {
            Entry::Ok(v) => Some(v),
            Entry::Err(_) => None,
        }
    }

    /// Reference to the error, if present.
    #[must_use]
    pub fn error(&self) -> Option<&ModpowError> {
        match self {
            Entry::Ok(_) => None,
            Entry::Err(e) => Some(e),
        }
    }
}

impl fmt::Display for Entry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Entry::Ok(v) => write!(f, "OK {v}"),
            Entry::Err(e) => write!(f, "ERR {} {e}", e.code()),
        }
    }
}

/// Aggregate statistics returned alongside a batch's per-request entries.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BatchReport {
    pub total: usize,
    pub succeeded: usize,
    pub failed: usize,
    /// Requests answered from the cache without any modular arithmetic.
    pub cache_hits: usize,
    /// Distinct entries currently stored in the cache after the batch.
    pub cache_size: usize,
    /// Successful results materialised as outputs (one per successful request).
    pub output_count: usize,
}
