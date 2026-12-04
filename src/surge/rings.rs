// SPDX-License-Identifier: Apache-2.0
//
// Rust port of the ring searches of surge 2.0 (surge.c: inducedpaths,
// findinducedcycles, find6rings, pathscan, arom_find_cycles).
// surge is by Brendan McKay and Christoph Steinbeck, copyright Brendan McKay;
// this translation into Rust was modified from it. See src/surge/NOTICE.

//! Ring searches on the simple graph. Rings are sets of edge numbers.

use super::bits::{Set, bit, popcount, take};

pub(crate) type EdgeNumbers = [[u8; 64]; 64];

fn induced_paths(
    g: &[Set],
    en: &EdgeNumbers,
    origin: usize,
    start: usize,
    body: Set,
    last: Set,
    path: Set,
    rings: &mut Vec<Set>,
) {
    let gs = g[start];
    let mut w = gs & last;
    while w != 0 {
        let i = take(&mut w);
        rings.push(path | bit(en[start][i] as usize) | bit(en[origin][i] as usize));
    }
    let mut w = gs & body;
    while w != 0 {
        let i = take(&mut w);
        induced_paths(
            g,
            en,
            origin,
            i,
            body & !gs,
            last & !bit(i) & !gs,
            path | bit(en[start][i] as usize),
            rings,
        );
    }
}

/// Every induced cycle ("ring" in the surge manual), as an edge set.
pub(crate) fn induced_cycles(g: &[Set], en: &EdgeNumbers, rings: &mut Vec<Set>) {
    rings.clear();
    let mut body = 0;
    for (i, &row) in g.iter().enumerate() {
        if popcount(row) > 1 {
            body |= bit(i);
        }
    }
    while body != 0 {
        let i = take(&mut body);
        let mut last = g[i] & body;
        let cni = g[i] | bit(i);
        while last != 0 {
            let j = take(&mut last);
            induced_paths(
                g,
                en,
                i,
                j,
                body & !cni,
                last,
                bit(en[i][j] as usize),
                rings,
            );
        }
    }
}

/// A cycle of length 2 mod 4 split into alternate edges.
#[derive(Clone, Copy, Debug)]
pub(crate) struct AromaticCycle {
    pub odd: Set,
    pub even: Set,
}

#[allow(clippy::too_many_arguments)]
fn path_scan(
    g: &[Set],
    en: &EdgeNumbers,
    first: usize,
    start: usize,
    mut body: Set,
    last: Set,
    this_even: Set,
    this_odd: Set,
    cycles: &mut Vec<AromaticCycle>,
) {
    let gs = g[start];
    let mut w = gs & last;
    let nc = popcount(w);
    let len = popcount(this_odd | this_even);
    if len.is_multiple_of(4) && nc != 0 {
        while w != 0 {
            let i = take(&mut w);
            cycles.push(AromaticCycle {
                even: this_even | bit(en[first][i] as usize),
                odd: this_odd | bit(en[start][i] as usize),
            });
        }
    }
    body &= !bit(start);
    let mut w = gs & body;
    while w != 0 {
        let i = take(&mut w);
        let e = bit(en[start][i] as usize);
        if len.is_multiple_of(2) {
            path_scan(
                g,
                en,
                first,
                i,
                body,
                last & !bit(i),
                this_even,
                this_odd | e,
                cycles,
            );
        } else {
            path_scan(
                g,
                en,
                first,
                i,
                body,
                last & !bit(i),
                this_even | e,
                this_odd,
                cycles,
            );
        }
    }
}

/// Cycles of length 2 mod 4 through vertices of degree 2 or 3, for `-R`.
pub(crate) fn aromatic_cycles(g: &[Set], en: &EdgeNumbers, cycles: &mut Vec<AromaticCycle>) {
    cycles.clear();
    let mut body = 0;
    for (j, &row) in g.iter().enumerate() {
        let d = popcount(row);
        if d > 1 && d < 4 {
            body |= bit(j);
        }
    }
    while body != 0 {
        let first = take(&mut body);
        let mut nbhd = g[first] & body;
        while nbhd != 0 {
            let j = take(&mut nbhd);
            path_scan(
                g,
                en,
                first,
                j,
                body,
                nbhd,
                0,
                bit(en[first][j] as usize),
                cycles,
            );
        }
    }
}
