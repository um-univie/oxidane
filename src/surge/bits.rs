// SPDX-License-Identifier: Apache-2.0
//
// Set-word helpers mirroring nauty's setword macros as used by surge.
// surge is by Brendan McKay and Christoph Steinbeck, copyright Brendan McKay;
// this translation into Rust was modified from it. See src/surge/NOTICE.

//! 64-bit sets in nauty's order: element 0 is the most significant bit.

pub(crate) type Set = u64;

/// nauty's `bit[i]`.
#[inline]
pub(crate) fn bit(i: usize) -> Set {
    1 << (63 - i)
}
/// nauty's `FIRSTBITNZ`; `w` must be nonzero.
#[inline]
pub(crate) fn first(w: Set) -> usize {
    w.leading_zeros() as usize
}
/// nauty's `TAKEBIT`: remove and return the first element.
#[inline]
pub(crate) fn take(w: &mut Set) -> usize {
    let i = first(*w);
    *w ^= bit(i);
    i
}
#[inline]
pub(crate) fn popcount(w: Set) -> u32 {
    w.count_ones()
}
/// nauty's `BITMASK(i)`: the elements after `i`.
#[inline]
pub(crate) fn after(i: usize) -> Set {
    if i >= 63 { 0 } else { !0 >> (i + 1) }
}

/// Widen the enumerator's machine-word rows to 64-bit sets.
#[inline]
pub(crate) fn rows_of<'b>(rows: &[usize], buf: &'b mut [Set; 64]) -> &'b [Set] {
    let shift = 64 - usize::BITS;
    for (o, &r) in buf.iter_mut().zip(rows) {
        *o = (r as u64) << shift;
    }
    &buf[..rows.len()]
}
