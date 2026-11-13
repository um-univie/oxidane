//! A set of small non-negative integers -- atom and bond indices -- as bits.
//!
//! Two sets are equal, hash alike and compare in order by their members alone,
//! however much room each has reserved: a set grown to hold atom 900 and then
//! emptied equals a fresh one.

use std::cmp::Ordering;
use std::fmt;
use std::hash::{Hash, Hasher};

const BITS: usize = u64::BITS as usize;

/// A growable set of `usize`, one bit per possible member.
#[derive(Clone, Default)]
pub struct BitSet {
    words: Vec<u64>,
}

impl BitSet {
    /// An empty set.
    pub fn new() -> Self {
        Self::default()
    }

    /// An empty set with room for members below `bits` before it grows.
    pub fn with_capacity(bits: usize) -> Self {
        Self {
            words: Vec::with_capacity(bits.div_ceil(BITS)),
        }
    }

    /// How many members it has room for without growing.
    pub fn capacity(&self) -> usize {
        self.words.capacity() * BITS
    }

    /// Adds `value`; `true` if it was not a member already.
    pub fn insert(&mut self, value: usize) -> bool {
        let (word, bit) = (value / BITS, value % BITS);
        if word >= self.words.len() {
            self.words.resize(word + 1, 0);
        }
        let mask = 1u64 << bit;
        let added = self.words[word] & mask == 0;
        self.words[word] |= mask;
        added
    }

    /// Removes `value`; `true` if it was a member.
    pub fn remove(&mut self, value: usize) -> bool {
        let (word, bit) = (value / BITS, value % BITS);
        let Some(slot) = self.words.get_mut(word) else {
            return false;
        };
        let mask = 1u64 << bit;
        let present = *slot & mask != 0;
        *slot &= !mask;
        present
    }

    /// Whether `value` is a member.
    pub fn contains(&self, value: usize) -> bool {
        self.words
            .get(value / BITS)
            .is_some_and(|word| word & (1u64 << (value % BITS)) != 0)
    }

    /// The number of members.
    pub fn len(&self) -> usize {
        self.words
            .iter()
            .map(|word| word.count_ones() as usize)
            .sum()
    }

    /// Whether it has no members.
    pub fn is_empty(&self) -> bool {
        self.words.iter().all(|&word| word == 0)
    }

    /// Removes every member, keeping the room.
    pub fn clear(&mut self) {
        self.words.iter_mut().for_each(|word| *word = 0);
    }

    /// The members, in increasing order.
    pub fn iter(&self) -> Iter<'_> {
        Iter::new(&self.words)
    }

    /// Adds every member of `other`.
    pub fn union_with(&mut self, other: &BitSet) {
        if self.words.len() < other.words.len() {
            self.words.resize(other.words.len(), 0);
        }
        for (word, &theirs) in self.words.iter_mut().zip(&other.words) {
            *word |= theirs;
        }
    }

    /// Keeps only the members also in `other`.
    pub fn intersect_with(&mut self, other: &BitSet) {
        for (index, word) in self.words.iter_mut().enumerate() {
            *word &= other.words.get(index).copied().unwrap_or(0);
        }
    }

    /// Removes every member of `other`.
    pub fn difference_with(&mut self, other: &BitSet) {
        for (word, &theirs) in self.words.iter_mut().zip(&other.words) {
            *word &= !theirs;
        }
    }

    /// The members of either set, in increasing order.
    pub fn union<'a>(&'a self, other: &'a BitSet) -> Iter<'a> {
        Iter::combined(&self.words, &other.words, |a, b| a | b)
    }

    /// The members of both sets, in increasing order.
    pub fn intersection<'a>(&'a self, other: &'a BitSet) -> Iter<'a> {
        Iter::combined(&self.words, &other.words, |a, b| a & b)
    }

    /// The members of this set not in `other`, in increasing order.
    pub fn difference<'a>(&'a self, other: &'a BitSet) -> Iter<'a> {
        Iter::combined(&self.words, &other.words, |a, b| a & !b)
    }

    /// Whether every member is also in `other`.
    pub fn is_subset(&self, other: &BitSet) -> bool {
        self.words
            .iter()
            .enumerate()
            .all(|(index, &word)| word & !other.words.get(index).copied().unwrap_or(0) == 0)
    }

    /// Whether every member of `other` is also in this set.
    pub fn is_superset(&self, other: &BitSet) -> bool {
        other.is_subset(self)
    }

    /// Whether the two sets share no member.
    pub fn is_disjoint(&self, other: &BitSet) -> bool {
        self.words
            .iter()
            .zip(&other.words)
            .all(|(&a, &b)| a & b == 0)
    }

    /// The words up to the last one with a member in it.
    fn significant(&self) -> &[u64] {
        let end = self
            .words
            .iter()
            .rposition(|&word| word != 0)
            .map_or(0, |last| last + 1);
        &self.words[..end]
    }
}

/// The members of a [`BitSet`], or of two combined, in increasing order.
#[derive(Clone)]
pub struct Iter<'a> {
    left: &'a [u64],
    right: &'a [u64],
    combine: fn(u64, u64) -> u64,
    index: usize,
    current: u64,
}

impl<'a> Iter<'a> {
    fn new(words: &'a [u64]) -> Self {
        Self::combined(words, &[], |a, _| a)
    }

    fn combined(left: &'a [u64], right: &'a [u64], combine: fn(u64, u64) -> u64) -> Self {
        let word = |index: usize| {
            combine(
                left.get(index).copied().unwrap_or(0),
                right.get(index).copied().unwrap_or(0),
            )
        };
        Iter {
            left,
            right,
            combine,
            index: 0,
            current: word(0),
        }
    }
}

impl Iterator for Iter<'_> {
    type Item = usize;

    fn next(&mut self) -> Option<usize> {
        let words = self.left.len().max(self.right.len());
        while self.current == 0 {
            self.index += 1;
            if self.index >= words {
                return None;
            }
            self.current = (self.combine)(
                self.left.get(self.index).copied().unwrap_or(0),
                self.right.get(self.index).copied().unwrap_or(0),
            );
        }
        let bit = self.current.trailing_zeros() as usize;
        self.current &= self.current - 1;
        Some(self.index * BITS + bit)
    }
}

impl<'a> IntoIterator for &'a BitSet {
    type Item = usize;
    type IntoIter = Iter<'a>;
    fn into_iter(self) -> Iter<'a> {
        self.iter()
    }
}

impl FromIterator<usize> for BitSet {
    fn from_iter<I: IntoIterator<Item = usize>>(values: I) -> Self {
        let mut set = BitSet::new();
        set.extend(values);
        set
    }
}

impl Extend<usize> for BitSet {
    fn extend<I: IntoIterator<Item = usize>>(&mut self, values: I) {
        for value in values {
            self.insert(value);
        }
    }
}

impl PartialEq for BitSet {
    fn eq(&self, other: &Self) -> bool {
        self.significant() == other.significant()
    }
}

impl Eq for BitSet {}

/// Each member in turn, so that hashed collections of sets iterate in the
/// order they did with the `bit-set` crate this replaced.
impl Hash for BitSet {
    fn hash<H: Hasher>(&self, state: &mut H) {
        for member in self {
            member.hash(state);
        }
    }
}

impl PartialOrd for BitSet {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Lexicographic by members in increasing order: `{0, 5}` before `{1}`.
impl Ord for BitSet {
    fn cmp(&self, other: &Self) -> Ordering {
        self.iter().cmp(other.iter())
    }
}

impl fmt::Debug for BitSet {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.debug_set().entries(self.iter()).finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn behaves_as_a_set() {
        let mut set = BitSet::with_capacity(10);
        assert!(set.insert(3));
        assert!(!set.insert(3));
        set.insert(70);
        set.insert(0);
        assert_eq!(set.iter().collect::<Vec<_>>(), vec![0, 3, 70]);
        assert_eq!(set.len(), 3);
        assert!(set.contains(70) && !set.contains(71) && !set.contains(10_000));
        assert!(set.remove(3) && !set.remove(3) && !set.remove(500));
        let other: BitSet = [0, 1, 200].into_iter().collect();
        assert_eq!(set.union(&other).collect::<Vec<_>>(), vec![0, 1, 70, 200]);
        assert_eq!(set.intersection(&other).collect::<Vec<_>>(), vec![0]);
        assert_eq!(set.difference(&other).collect::<Vec<_>>(), vec![70]);
        let mut both = set.clone();
        both.union_with(&other);
        assert!(set.is_subset(&both) && both.is_superset(&other));
        both.intersect_with(&other);
        assert_eq!(both, other);
        assert!(!set.is_disjoint(&other));
    }

    #[test]
    fn equality_ignores_reserved_room() {
        let mut grown = BitSet::new();
        grown.insert(900);
        grown.remove(900);
        grown.insert(2);
        let fresh: BitSet = [2].into_iter().collect();
        assert_eq!(grown, fresh);
        let hash = |set: &BitSet| {
            let mut hasher = std::collections::hash_map::DefaultHasher::new();
            set.hash(&mut hasher);
            hasher.finish()
        };
        assert_eq!(hash(&grown), hash(&fresh));
        assert_eq!(grown.cmp(&fresh), Ordering::Equal);
        let empty = BitSet::new();
        assert!(empty.is_empty() && empty.iter().next().is_none());
    }
}
