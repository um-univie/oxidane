//! Hash maps and sets keyed by an integer that is its own hash.
//!
//! Atom and bond indices are small, distinct and already spread out, so
//! running them through a real hash function buys nothing. [`IntMap`] and
//! [`IntSet`] are the standard collections with a hasher that hands the key
//! back unchanged.

use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};

/// A [`Hasher`] whose hash of an integer is the integer.
///
/// It takes one integer per hash, which is what an integer key's `Hash`
/// writes. Anything else -- a string, a tuple -- is a mistake, and panics in
/// a debug build.
#[derive(Clone, Copy, Debug, Default)]
pub struct IdentityHasher(u64);

impl Hasher for IdentityHasher {
    fn write(&mut self, _: &[u8]) {
        debug_assert!(false, "IdentityHasher hashes integers only");
    }

    fn write_u8(&mut self, n: u8) {
        self.0 = u64::from(n);
    }
    fn write_u16(&mut self, n: u16) {
        self.0 = u64::from(n);
    }
    fn write_u32(&mut self, n: u32) {
        self.0 = u64::from(n);
    }
    fn write_u64(&mut self, n: u64) {
        self.0 = n;
    }
    fn write_usize(&mut self, n: usize) {
        self.0 = n as u64;
    }
    fn write_i8(&mut self, n: i8) {
        self.0 = n as u64;
    }
    fn write_i16(&mut self, n: i16) {
        self.0 = n as u64;
    }
    fn write_i32(&mut self, n: i32) {
        self.0 = n as u64;
    }
    fn write_i64(&mut self, n: i64) {
        self.0 = n as u64;
    }
    fn write_isize(&mut self, n: isize) {
        self.0 = n as u64;
    }

    fn finish(&self) -> u64 {
        self.0
    }
}

/// A [`HashMap`] keyed by an integer, hashed as itself.
pub type IntMap<K, V> = HashMap<K, V, BuildHasherDefault<IdentityHasher>>;

/// A [`HashSet`] of integers, hashed as themselves.
pub type IntSet<T> = HashSet<T, BuildHasherDefault<IdentityHasher>>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn integers_hash_to_themselves() {
        let mut map = IntMap::<usize, &str>::default();
        map.insert(3, "three");
        map.insert(1_000_000, "a million");
        assert_eq!(map[&3], "three");
        assert_eq!(map.get(&1_000_000), Some(&"a million"));
        let set: IntSet<u32> = [5, 5, 7].into_iter().collect();
        assert_eq!(set.len(), 2);
        let mut hasher = IdentityHasher::default();
        hasher.write_usize(42);
        assert_eq!(hasher.finish(), 42);
    }
}
