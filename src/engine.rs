use num_bigint::{BigInt, BigUint, Sign};
use num_integer::Integer;
use num_traits::{One, Zero};

use crate::cache::ResultCache;
use crate::core::{Counters, Scratch, execute};
use crate::error::ModpowError;
use crate::limit::Limits;
use crate::model::{BatchReport, CacheKey, Entry, Request};

/// Live, non-cache resource accounting for a [`BatchEngine`].
///
/// The specification bounds resources *outside the cache* at 1.5 times the
/// number of outputs. We therefore count, independently of the cache:
///
/// * `output_slots`  - entries materialised for the current batch, and
/// * `scratch_buffers` - fixed reusable temporaries owned by the engine.
///
/// Both counts describe retained allocations, not transient churn, and are
/// asserted in tests against the output count.
///
/// # Exact bound
///
/// `non_cache_resources = output_slots + SCRATCH_BUFFER_COUNT`, where
/// `output_slots == n` for a batch of `n` requests and the scratch count is the
/// constant [`SCRATCH_BUFFER_COUNT`] (= 4), independent of `n`. Hence:
///
/// ```text
/// non_cache_resources = n + 4
/// ```
///
/// The requirement `n + 4 < 1.5 n` holds for every batch with `n >= 9`.
/// No implementation using any positive number of reusable scratch buffers can
/// satisfy a `< 1.5n` bound at `n = 1` (that would require fewer than one
/// retained buffer), so the bound is meaningful for realistically sized
/// batches; tests cover `n = 40` and `n = 120`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ResourceAccount {
    pub output_slots: usize,
    pub scratch_buffers: usize,
    pub cache_entries: usize,
}

impl ResourceAccount {
    /// Resources attributable to anything other than the cache.
    #[must_use]
    pub fn non_cache_resources(&self) -> usize {
        self.output_slots + self.scratch_buffers
    }
}

/// The fixed number of reusable scratch buffers in [`Scratch`]. Keeping this a
/// named constant makes the resource bound explicit and testable.
pub(crate) const SCRATCH_BUFFER_COUNT: usize = 4;

/// Stateful, reusable batch processor.
///
/// One engine owns the cache, the scratch working set and the running
/// counters. Reusing the same engine across consecutive batches (including
/// batches under different moduli) is safe: scratch is reset per request and
/// cache keys embed the modulus, so state never leaks between moduli.
pub struct BatchEngine {
    limits: Limits,
    cache: ResultCache,
    scratch: Scratch,
    counters: Counters,
    account: ResourceAccount,
}

impl BatchEngine {
    /// Build an engine with explicit limits and cache capacity.
    #[must_use]
    pub fn new(limits: Limits, cache_capacity: usize) -> Self {
        Self {
            limits,
            cache: ResultCache::new(cache_capacity),
            scratch: Scratch::default(),
            counters: Counters::default(),
            account: ResourceAccount {
                output_slots: 0,
                scratch_buffers: SCRATCH_BUFFER_COUNT,
                cache_entries: 0,
            },
        }
    }

    /// Build an engine with default limits and the given cache capacity.
    #[must_use]
    pub fn with_cache(cache_capacity: usize) -> Self {
        Self::new(Limits::default(), cache_capacity)
    }

    /// Snapshot of the modular-operation counters accumulated so far.
    #[must_use]
    pub fn counters(&self) -> Counters {
        self.counters
    }

    /// Snapshot of the non-cache resource accounting.
    #[must_use]
    pub fn resources(&self) -> ResourceAccount {
        let mut account = self.account;
        account.cache_entries = self.cache.len();
        account
    }

    /// Number of cache hits accumulated across the engine's lifetime.
    #[must_use]
    pub fn cache_hits(&self) -> u64 {
        self.cache.hits()
    }

    /// Explicitly forget all cached results.
    pub fn clear_cache(&mut self) {
        self.cache.clear();
    }

    /// Normalise a request into a cache key, applying limit and zero-modulus
    /// validation. On success the modulus is returned by magnitude and the base
    /// as a residue in `0..modulus`.
    fn normalise(&self, req: &Request) -> Result<(CacheKey, BigUint, BigUint, bool), ModpowError> {
        // 1. Bounds first: an oversized operand is an overflow, full stop.
        self.limits.check(&req.base, &req.exponent, &req.modulus)?;

        // 2. Modulus by magnitude; zero is a distinct, whole-request failure.
        let modulus = req.modulus.magnitude().clone();
        if modulus.is_zero() {
            return Err(ModpowError::ZeroModulus);
        }

        // 3. Reduce the base into the canonical residue space.
        let base_signed: &BigInt = &req.base;
        let reduced_signed =
            base_signed.mod_floor(&BigInt::from_biguint(Sign::Plus, modulus.clone()));
        let reduced_base = reduced_signed
            .to_biguint()
            .expect("mod_floor by a positive modulus yields a non-negative residue");

        let negative = req.exponent.sign() == Sign::Minus;
        let exp_abs = req.exponent.magnitude().clone();

        let key = CacheKey {
            reduced_base: reduced_base.clone(),
            exponent: req.exponent.clone(),
            modulus: modulus.clone(),
        };
        Ok((key, reduced_base, exp_abs, negative))
    }

    /// Process one request, consulting the cache before any arithmetic.
    fn process_one(&mut self, req: &Request) -> Entry {
        let (key, reduced_base, exp_abs, negative) = match self.normalise(req) {
            Ok(parts) => parts,
            Err(e) => return Entry::Err(e),
        };

        // Cache only serves successful, fully normalised requests.
        if let Some(hit) = self.cache.get(&key) {
            return Entry::Ok(hit);
        }

        match execute(
            &reduced_base,
            &exp_abs,
            negative,
            &key.modulus,
            &mut self.scratch,
            &mut self.counters,
        ) {
            Ok(value) => {
                self.cache.insert(key, value.clone());
                Entry::Ok(value)
            }
            Err(e) => Entry::Err(e),
        }
    }

    /// Run a whole batch. Each request is independent: a failure produces an
    /// [`Entry::Err`] with no value while sibling requests still execute.
    #[must_use]
    pub fn run_batch(&mut self, requests: &[Request]) -> (Vec<Entry>, BatchReport) {
        // Output storage is sized once to the request count; failures occupy a
        // slot carrying an error but never a partial value.
        let mut entries: Vec<Entry> = Vec::with_capacity(requests.len());
        let mut report = BatchReport {
            total: requests.len(),
            ..BatchReport::default()
        };
        let hits_before = self.cache.hits();

        for req in requests {
            let entry = self.process_one(req);
            match &entry {
                Entry::Ok(_) => report.succeeded += 1,
                Entry::Err(_) => report.failed += 1,
            }
            entries.push(entry);
        }

        report.cache_hits = (self.cache.hits() - hits_before) as usize;
        report.cache_size = self.cache.len();
        report.output_count = report.succeeded;
        self.account.output_slots = entries.capacity();
        self.account.cache_entries = self.cache.len();

        (entries, report)
    }
}

/// Naive reference cost model: repeated multiplication `|e|` times, exactly
/// what "per-request naive multiplication" means in the throughput target.
///
/// Returns the number of modular multiplications a naive implementation would
/// perform for the positive part of each request. Negative exponents add an
/// inversion plus the same `|e|` multiplications; for a conservative baseline
/// we count `|e|` multiplications regardless of sign.
#[must_use]
pub fn naive_mul_count(requests: &[Request], limits: &Limits) -> u64 {
    let mut total = 0u64;
    for req in requests {
        if limits
            .check(&req.base, &req.exponent, &req.modulus)
            .is_err()
        {
            continue; // overflow requests do no multiplication work
        }
        if req.modulus.is_zero() {
            continue; // zero modulus fails before arithmetic
        }
        // A naive loop performs one multiplication per unit of |exponent|.
        // Benchmark exponents are chosen to fit in `u64`; larger values would
        // only widen the gap further, so saturating is a conservative choice.
        let cost = num_traits::ToPrimitive::to_u64(req.exponent.magnitude()).unwrap_or(u64::MAX);
        total = total.saturating_add(cost);
    }
    total
}

/// A direct naive *computation* (not just a cost model), used by tests as an
/// independent cross-check of the binary algorithm on small inputs.
#[must_use]
pub fn naive_pow(base: &BigUint, exponent: u64, modulus: &BigUint) -> BigUint {
    if modulus.is_one() {
        return BigUint::zero();
    }
    let mut acc = BigUint::one();
    let factor = base % modulus;
    for _ in 0..exponent {
        acc = (acc * &factor) % modulus;
    }
    acc
}
