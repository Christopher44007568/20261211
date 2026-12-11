use std::collections::HashMap;

use num_bigint::BigUint;

use crate::model::CacheKey;

/// A bounded, correctness-only memoisation cache for successful residues.
///
/// Only successful computations are ever stored; failures are recomputed on
/// repeat and never poison the cache. The cache is keyed on the fully
/// normalised [`CacheKey`], so identical requests arriving under different
/// modulus contexts cannot collide.
///
/// A hard `max_entries` cap prevents the cache itself from growing without
/// bound. When full, existing entries remain available (hits keep working) but
/// new distinct results are simply not inserted.
#[derive(Debug)]
pub struct ResultCache {
    map: HashMap<CacheKey, BigUint>,
    max_entries: usize,
    hits: u64,
    misses: u64,
}

impl ResultCache {
    /// Create a cache that will hold at most `max_entries` distinct results.
    ///
    /// A `max_entries` of zero disables caching entirely.
    #[must_use]
    pub fn new(max_entries: usize) -> Self {
        Self {
            map: HashMap::with_capacity(max_entries.min(1024)),
            max_entries,
            hits: 0,
            misses: 0,
        }
    }

    /// Number of results currently cached.
    #[must_use]
    pub fn len(&self) -> usize {
        self.map.len()
    }

    /// Cumulative cache hits since creation.
    #[must_use]
    pub fn hits(&self) -> u64 {
        self.hits
    }

    /// Look up a previously computed residue.
    #[must_use]
    pub fn get(&mut self, key: &CacheKey) -> Option<BigUint> {
        match self.map.get(key) {
            Some(v) => {
                self.hits += 1;
                Some(v.clone())
            }
            None => {
                self.misses += 1;
                None
            }
        }
    }

    /// Store a successful result. No-op when caching is disabled or full.
    pub fn insert(&mut self, key: CacheKey, value: BigUint) {
        if self.max_entries == 0 || self.map.len() >= self.max_entries {
            return;
        }
        self.map.entry(key).or_insert(value);
    }

    /// Drop all cached state. Used to demonstrate explicit state isolation.
    pub fn clear(&mut self) {
        self.map.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_bigint::BigUint;
    use num_traits::FromPrimitive;

    fn key(n: u64) -> CacheKey {
        CacheKey {
            reduced_base: BigUint::from_u64(n).unwrap(),
            exponent: 2.into(),
            modulus: BigUint::from_u64(7).unwrap(),
        }
    }

    #[test]
    fn bounded_cache_serves_hits_and_caps_size() {
        let mut cache = ResultCache::new(2);
        cache.insert(key(1), BigUint::from_u64(1).unwrap());
        cache.insert(key(2), BigUint::from_u64(4).unwrap());
        // Third insert must be rejected once full.
        cache.insert(key(3), BigUint::from_u64(2).unwrap());
        assert_eq!(cache.len(), 2);
        assert!(cache.get(&key(1)).is_some());
        assert!(cache.get(&key(3)).is_none());
        assert_eq!(cache.hits(), 1);
    }

    #[test]
    fn zero_capacity_disables_caching() {
        let mut cache = ResultCache::new(0);
        cache.insert(key(1), BigUint::from_u64(1).unwrap());
        assert_eq!(cache.len(), 0);
        assert!(cache.get(&key(1)).is_none());
    }
}
