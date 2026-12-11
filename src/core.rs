use num_bigint::BigUint;
use num_integer::Integer;
use num_traits::{One, Zero};

use crate::error::ModpowError;

/// Reusable working storage for one computation at a time.
///
/// The engine owns a single [`Scratch`] and hands `&mut` access to each request
/// sequentially. All temporaries live here and are reset between requests, so
/// per-request transient memory is constant rather than proportional to the
/// number of requests.
#[derive(Default)]
pub struct Scratch {
    pub result: BigUint,
    pub base: BigUint,
    pub acc: BigUint,
    pub tmp: BigUint,
}

impl Scratch {
    /// Return every buffer to the zero state. The allocations themselves are
    /// retained (capacity reuse) but no operand data leaks across requests.
    pub fn reset(&mut self) {
        self.result.set_zero();
        self.base.set_zero();
        self.acc.set_zero();
        self.tmp.set_zero();
    }
}

/// Counters describing the exact modular-multiplication work performed.
///
/// Counters, not wall-clock timing, are used for the throughput assertion:
/// they are deterministic and independent of host speed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counters {
    /// Modular multiplications executed by the binary exponentiation loop.
    pub mod_muls: u64,
    /// Squarings counted separately from general multiplications.
    pub mod_squares: u64,
    /// Modular reductions used while normalising operands.
    pub reductions: u64,
}

impl Counters {
    /// Every modular operation the binary algorithm performs
    /// (squarings and general multiplications alike).
    #[must_use]
    pub fn total_mod_ops(&self) -> u64 {
        self.mod_muls + self.mod_squares
    }
}

/// `(base * rhs) % modulus` performed in place on `lhs`, reusing `tmp`.
#[inline]
fn mul_mod(
    lhs: &mut BigUint,
    rhs: &BigUint,
    modulus: &BigUint,
    tmp: &mut BigUint,
    c: &mut Counters,
) {
    // Rotate buffers: take `lhs`'s storage, compute into the spare `tmp`, then
    // hand ownership back without cloning a big integer.
    let taken = std::mem::take(lhs);
    *tmp = (taken * rhs) % modulus;
    std::mem::swap(lhs, tmp);
    c.mod_muls += 1;
}

/// `lhs = lhs^2 % modulus`, reusing `tmp`.
#[inline]
fn square_mod(lhs: &mut BigUint, modulus: &BigUint, tmp: &mut BigUint, c: &mut Counters) {
    let taken = std::mem::take(lhs);
    *tmp = (&taken * &taken) % modulus;
    std::mem::swap(lhs, tmp);
    c.mod_squares += 1;
}

/// Right-to-left binary modular exponentiation for a non-negative exponent.
///
/// The algorithm is exact (no probabilistic step, no fixed-width truncation):
/// every multiplication is followed by a modular reduction, so no intermediate
/// value can exceed roughly `modulus^2`.
///
/// Returns the canonical residue in `0..modulus`.
pub fn pow_positive(
    base: &BigUint,
    exponent: &BigUint,
    modulus: &BigUint,
    scratch: &mut Scratch,
    counters: &mut Counters,
) -> BigUint {
    debug_assert!(!modulus.is_zero(), "zero modulus must be rejected earlier");
    scratch.reset();

    // Modulus 1: every residue is 0. Handle first so the general loop can rely
    // on modulus >= 2.
    if modulus.is_one() {
        return BigUint::zero();
    }

    scratch.base = base % modulus;
    counters.reductions += 1;
    scratch.result.set_one();
    scratch.acc = exponent.clone();

    while !scratch.acc.is_zero() {
        if scratch.acc.is_odd() {
            // Disjoint field borrows in one call are allowed by the borrow
            // checker: base is read while result and tmp are mutated.
            mul_mod(
                &mut scratch.result,
                &scratch.base,
                modulus,
                &mut scratch.tmp,
                counters,
            );
            scratch.acc -= 1u32;
        } else {
            square_mod(&mut scratch.base, modulus, &mut scratch.tmp, counters);
            scratch.acc >>= 1;
        }
    }

    scratch.result.clone()
}

/// Greatest common divisor used to decide invertibility.
///
/// Returned as a `BigUint`; the caller stringifies it for the error payload.
#[must_use]
pub fn gcd(a: &BigUint, b: &BigUint) -> BigUint {
    a.gcd(b)
}

/// Modular inverse via the extended Euclidean algorithm.
///
/// Returns `None` exactly when `base` and `modulus` are not coprime, matching
/// the [`ModpowError::NotInvertible`] condition.
#[must_use]
pub fn mod_inverse(base: &BigUint, modulus: &BigUint) -> Option<BigUint> {
    base.modinv(modulus)
}

/// Full single-request entry point used by the engine.
///
/// `reduced_base` and `modulus` are already normalised unsigned residues with
/// `modulus >= 1`; `exp_abs` is `|exponent|`; `negative` records the exponent
/// sign. On success the canonical residue is returned. On failure no value is
/// produced and `scratch` is reset so the next request starts clean.
pub fn execute(
    reduced_base: &BigUint,
    exp_abs: &BigUint,
    negative: bool,
    modulus: &BigUint,
    scratch: &mut Scratch,
    counters: &mut Counters,
) -> Result<BigUint, ModpowError> {
    let outcome = run_inner(reduced_base, exp_abs, negative, modulus, scratch, counters);
    if outcome.is_err() {
        // Defensive: a failed request leaves no operand state behind.
        scratch.reset();
    }
    outcome
}

fn run_inner(
    reduced_base: &BigUint,
    exp_abs: &BigUint,
    negative: bool,
    modulus: &BigUint,
    scratch: &mut Scratch,
    counters: &mut Counters,
) -> Result<BigUint, ModpowError> {
    // Negative exponent: base^-|e| mod m requires the inverse to exist.
    if negative {
        // Zero exponent with a negative sign is still exponent zero; the sign
        // is irrelevant. Detect before the invertibility requirement so that
        // (-0) behaves exactly like 0.
        if exp_abs.is_zero() {
            return Ok(pow_positive(
                reduced_base,
                exp_abs,
                modulus,
                scratch,
                counters,
            ));
        }
        let common = gcd(reduced_base, modulus);
        if !common.is_one() {
            return Err(ModpowError::NotInvertible {
                gcd: common.to_string(),
            });
        }
        let inverse = mod_inverse(reduced_base, modulus).expect(
            "gcd == 1 guarantees an inverse; modinv returning None here is a library contradiction",
        );
        return Ok(pow_positive(&inverse, exp_abs, modulus, scratch, counters));
    }

    Ok(pow_positive(
        reduced_base,
        exp_abs,
        modulus,
        scratch,
        counters,
    ))
}
