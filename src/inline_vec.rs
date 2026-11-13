//! A vector of at most `N` elements kept inline, with no heap allocation.
//!
//! An atom's bonds are the reason this exists: every atom holds a handful,
//! never more than [`crate::atom::BOND_CAPACITY`], and a molecule is a vector
//! of them. Keeping each list inline puts a molecule's whole bond table in one
//! allocation and makes adding or removing a bond a write into memory the atom
//! already owns.

use std::fmt;
use std::ops::{Deref, DerefMut};

/// Up to `N` copies of `T`, stored inline.
///
/// It reads as a slice -- indexing, iteration, `len`, `sort`, `contains` --
/// and adds the operations that change its length. Those panic past `N`, as
/// indexing past the end of a slice does; [`InlineVec::try_push`] is the one
/// that asks first.
#[derive(Clone, Copy)]
pub struct InlineVec<T: Copy + Default, const N: usize> {
    items: [T; N],
    len: usize,
}

impl<T: Copy + Default, const N: usize> InlineVec<T, N> {
    /// An empty vector.
    pub fn new() -> Self {
        Self {
            items: [T::default(); N],
            len: 0,
        }
    }

    /// How many elements it can hold.
    pub const fn capacity(&self) -> usize {
        N
    }

    /// Whether it holds `N` elements already.
    pub fn is_full(&self) -> bool {
        self.len == N
    }

    /// Appends `item`.
    ///
    /// # Panics
    ///
    /// If it already holds `N` elements.
    pub fn push(&mut self, item: T) {
        if self.try_push(item).is_some() {
            panic!("InlineVec holds at most {N} elements");
        }
    }

    /// Appends `item`, or hands it back if there is no room.
    pub fn try_push(&mut self, item: T) -> Option<T> {
        if self.len == N {
            return Some(item);
        }
        self.items[self.len] = item;
        self.len += 1;
        None
    }

    /// Removes and returns the last element.
    pub fn pop(&mut self) -> Option<T> {
        if self.len == 0 {
            return None;
        }
        self.len -= 1;
        Some(std::mem::take(&mut self.items[self.len]))
    }

    /// Inserts `item` at `index`, shifting what follows one place on.
    ///
    /// # Panics
    ///
    /// If `index > len` or it is full.
    pub fn insert(&mut self, index: usize, item: T) {
        assert!(
            index <= self.len,
            "insertion index {index} past length {}",
            self.len
        );
        assert!(self.len < N, "InlineVec holds at most {N} elements");
        self.items.copy_within(index..self.len, index + 1);
        self.items[index] = item;
        self.len += 1;
    }

    /// Removes and returns the element at `index`, shifting what follows
    /// back one place.
    ///
    /// # Panics
    ///
    /// If `index >= len`.
    pub fn remove(&mut self, index: usize) -> T {
        assert!(
            index < self.len,
            "removal index {index} past length {}",
            self.len
        );
        let item = self.items[index];
        self.items.copy_within(index + 1..self.len, index);
        self.len -= 1;
        self.items[self.len] = T::default();
        item
    }

    /// Removes and returns the element at `index`, moving the last one into
    /// its place.
    ///
    /// # Panics
    ///
    /// If `index >= len`.
    pub fn swap_remove(&mut self, index: usize) -> T {
        assert!(
            index < self.len,
            "removal index {index} past length {}",
            self.len
        );
        let item = self.items[index];
        self.len -= 1;
        self.items[index] = self.items[self.len];
        self.items[self.len] = T::default();
        item
    }

    /// Keeps the elements `keep` says yes to, in order.
    pub fn retain(&mut self, mut keep: impl FnMut(&T) -> bool) {
        let mut kept = 0;
        for index in 0..self.len {
            let item = self.items[index];
            if keep(&item) {
                self.items[kept] = item;
                kept += 1;
            }
        }
        self.truncate(kept);
    }

    /// Shortens it to `len` elements; no effect if it is already that short.
    pub fn truncate(&mut self, len: usize) {
        while self.len > len {
            self.len -= 1;
            self.items[self.len] = T::default();
        }
    }

    /// Removes every element.
    pub fn clear(&mut self) {
        self.truncate(0);
    }

    /// The elements, as a slice.
    pub fn as_slice(&self) -> &[T] {
        &self.items[..self.len]
    }

    /// The elements, as a mutable slice.
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.items[..self.len]
    }
}

impl<T: Copy + Default, const N: usize> Default for InlineVec<T, N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Copy + Default, const N: usize> Deref for InlineVec<T, N> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T: Copy + Default, const N: usize> DerefMut for InlineVec<T, N> {
    fn deref_mut(&mut self) -> &mut [T] {
        self.as_mut_slice()
    }
}

impl<T: Copy + Default + fmt::Debug, const N: usize> fmt::Debug for InlineVec<T, N> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.debug_list().entries(self.as_slice()).finish()
    }
}

impl<T: Copy + Default + PartialEq, const N: usize> PartialEq for InlineVec<T, N> {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl<T: Copy + Default + Eq, const N: usize> Eq for InlineVec<T, N> {}

impl<T: Copy + Default + std::hash::Hash, const N: usize> std::hash::Hash for InlineVec<T, N> {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.as_slice().hash(state);
    }
}

impl<T: Copy + Default, const N: usize> Extend<T> for InlineVec<T, N> {
    /// # Panics
    ///
    /// If the items do not fit.
    fn extend<I: IntoIterator<Item = T>>(&mut self, items: I) {
        for item in items {
            self.push(item);
        }
    }
}

impl<T: Copy + Default, const N: usize> FromIterator<T> for InlineVec<T, N> {
    /// # Panics
    ///
    /// If there are more than `N` items.
    fn from_iter<I: IntoIterator<Item = T>>(items: I) -> Self {
        let mut vec = Self::new();
        vec.extend(items);
        vec
    }
}

impl<'a, T: Copy + Default, const N: usize> IntoIterator for &'a InlineVec<T, N> {
    type Item = &'a T;
    type IntoIter = std::slice::Iter<'a, T>;
    fn into_iter(self) -> Self::IntoIter {
        self.as_slice().iter()
    }
}

impl<'a, T: Copy + Default, const N: usize> IntoIterator for &'a mut InlineVec<T, N> {
    type Item = &'a mut T;
    type IntoIter = std::slice::IterMut<'a, T>;
    fn into_iter(self) -> Self::IntoIter {
        self.as_mut_slice().iter_mut()
    }
}

impl<T: Copy + Default, const N: usize> IntoIterator for InlineVec<T, N> {
    type Item = T;
    type IntoIter = std::iter::Take<std::array::IntoIter<T, N>>;
    fn into_iter(self) -> Self::IntoIter {
        self.items.into_iter().take(self.len)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn behaves_like_a_short_vec() {
        let mut vec: InlineVec<u32, 4> = [3, 1, 2].into_iter().collect();
        assert_eq!(vec.len(), 3);
        vec.sort_unstable();
        assert_eq!(vec.as_slice(), &[1, 2, 3]);
        vec.insert(0, 9);
        assert!(vec.is_full());
        assert_eq!(vec.try_push(5), Some(5));
        assert_eq!(vec.remove(1), 1);
        assert_eq!(vec.as_slice(), &[9, 2, 3]);
        vec.retain(|&item| item != 2);
        assert_eq!(vec.as_slice(), &[9, 3]);
        assert_eq!(vec.swap_remove(0), 9);
        assert_eq!(vec.as_slice(), &[3]);
        assert_eq!(vec.pop(), Some(3));
        assert!(vec.is_empty());
        let copy = vec;
        assert_eq!(copy, vec);
        assert_eq!(vec.into_iter().count(), 0);
    }

    #[test]
    #[should_panic]
    fn pushing_past_capacity_panics() {
        let mut vec: InlineVec<u8, 1> = InlineVec::new();
        vec.push(1);
        vec.push(2);
    }
}
