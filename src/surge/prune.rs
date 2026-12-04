// SPDX-License-Identifier: Apache-2.0
//
// Rust port of surgepreprune and surgeprune of surge 2.0 (surge.c), with the
// triangle-free, square-free and bipartite restrictions that surge requests
// from its graph generator.
// surge is by Brendan McKay and Christoph Steinbeck, copyright Brendan McKay;
// this translation into Rust was modified from it. See src/surge/NOTICE.

//! Pruning during graph generation: cycle counts and forbidden subgraphs.

use super::Settings;
use super::bits::{Set, after, bit, first, popcount, rows_of, take};
use canonaut::enumerate::{EnumeratePrune, EnumeratedGraph};

const SLOTS: usize = 65;

/// Per-order state. Each count for `n` vertices is derived from the count
/// for `n - 1`, which the enumerator's hook order guarantees belongs to the
/// parent.
pub(crate) struct SurgePrune<'a> {
    settings: &'a Settings,
    count3: [i64; SLOTS],
    count4: [i64; SLOTS],
    count5: [i64; SLOTS],
    count6: [i64; SLOTS],
    cycle34: [Set; SLOTS],
}

impl<'a> SurgePrune<'a> {
    pub(crate) fn new(settings: &'a Settings) -> Self {
        Self {
            settings,
            count3: [0; SLOTS],
            count4: [0; SLOTS],
            count5: [0; SLOTS],
            count6: [0; SLOTS],
            cycle34: [0; SLOTS],
        }
    }
}

/// True if `g` (with `n` rows) has an odd cycle.
fn not_bipartite(g: &[Set]) -> bool {
    let n = g.len();
    let all = if n == 64 { !0 } else { !(!0u64 >> n) };
    let mut unseen = all;
    while unseen != 0 {
        let start = first(unseen);
        let (mut side_a, mut side_b) = (bit(start), 0);
        let mut frontier = bit(start);
        unseen &= !frontier;
        let mut on_a = true;
        while frontier != 0 {
            let mut next = 0;
            let mut f = frontier;
            while f != 0 {
                let v = take(&mut f);
                next |= g[v];
            }
            // Neighbours of side A belong to side B and vice versa.
            if on_a {
                if next & side_a != 0 {
                    return true;
                }
                side_b |= next;
            } else {
                if next & side_b != 0 {
                    return true;
                }
                side_a |= next;
            }
            frontier = next & unseen;
            unseen &= !next;
            on_a = !on_a;
        }
    }
    false
}

impl EnumeratePrune for SurgePrune<'_> {
    fn preprune(&mut self, graph: EnumeratedGraph<'_>, _target: usize) -> bool {
        let mut buf = [0; 64];
        let g = rows_of(graph.adjacency(), &mut buf);
        let n = g.len();
        let s = self.settings;
        let last = g[n - 1];

        // Triangle-free, square-free and bipartite graphs, which surge requests
        // when the corresponding bound is zero.
        if s.triangle_free {
            let mut w = last;
            while w != 0 {
                if g[take(&mut w)] & last != 0 {
                    return true;
                }
            }
        }
        if s.square_free && (0..n - 1).any(|i| popcount(g[i] & last) >= 2) {
            return true;
        }
        if s.bipartite && not_bipartite(g) {
            return true;
        }

        if s.bad9 {
            if n <= 2 {
                self.cycle34[n] = 0;
            } else {
                let mut c34 = self.cycle34[n - 1];
                if s.triangles.is_none() {
                    let mut w = last;
                    while w != 0 {
                        let i = take(&mut w);
                        let ww = g[i] & w;
                        if popcount(ww) > 1 {
                            return true;
                        }
                        if ww != 0 {
                            let cyc = bit(n - 1) | bit(i) | ww;
                            if c34 & cyc != 0 {
                                return true;
                            }
                            c34 |= cyc;
                        }
                    }
                }
                if s.squares.is_none() {
                    for i in (0..n - 1).rev() {
                        let w = g[i] & last;
                        if popcount(w) > 2 {
                            return true;
                        }
                        if popcount(w) == 2 {
                            let cyc = bit(n - 1) | bit(i) | w;
                            if c34 & cyc != 0 {
                                return true;
                            }
                            c34 |= cyc;
                        }
                    }
                }
                self.cycle34[n] = c34;
            }
        }
        false
    }

    fn prune(&mut self, graph: EnumeratedGraph<'_>, nmax: usize) -> bool {
        let mut buf = [0; 64];
        let g = rows_of(graph.adjacency(), &mut buf);
        let n = g.len();
        let s = self.settings;
        let mask_after = after;

        if let Some((lo, hi)) = s.triangles {
            if n <= 2 {
                self.count3[n] = 0;
            } else {
                let mut extra = 0i64;
                let mut w = g[n - 1];
                while w != 0 {
                    let i = take(&mut w);
                    extra += popcount(g[i] & w) as i64;
                }
                self.count3[n] = self.count3[n - 1] + extra;
                if self.count3[n] > hi {
                    return true;
                }
            }
            if n == nmax && self.count3[n] < lo {
                return true;
            }
        }

        if let Some((lo, hi)) = s.squares {
            if n <= 3 {
                self.count4[n] = 0;
            } else {
                let mut extra = 0i64;
                for row in &g[..n - 1] {
                    let k = popcount(row & g[n - 1]) as i64;
                    extra += k * k - k;
                }
                self.count4[n] = self.count4[n - 1] + extra / 2;
                if self.count4[n] > hi {
                    return true;
                }
            }
            if n == nmax && self.count4[n] < lo {
                return true;
            }
        }

        if let Some((lo, hi)) = s.pentagons {
            if n <= 4 {
                self.count5[n] = 0;
            } else {
                let mut extra = 0i64;
                for y in 1..n - 1 {
                    // surge: g[y] & ~BITMASK(y), the neighbours before y.
                    let mut w = g[y] & !mask_after(y);
                    while w != 0 {
                        let x = take(&mut w);
                        let ax = (g[x] & g[n - 1]) & !bit(y);
                        let ay = (g[y] & g[n - 1]) & !bit(x);
                        extra +=
                            popcount(ax) as i64 * popcount(ay) as i64 - popcount(ax & ay) as i64;
                    }
                }
                self.count5[n] = self.count5[n - 1] + extra;
                if self.count5[n] > hi {
                    return true;
                }
            }
            if n == nmax && self.count5[n] < lo {
                return true;
            }
        }

        if let Some((lo, hi)) = s.hexagons {
            if n <= 4 {
                self.count6[n] = 0;
            } else {
                let mut extra = 0i64;
                let gn = g[n - 1];
                for y in 1..n - 1 {
                    if g[y] & gn == 0 {
                        continue;
                    }
                    for x in 0..y {
                        if g[x] & g[y] != 0 && g[x] & gn != 0 {
                            let bitxyn = bit(x) | bit(y) | bit(n - 1);
                            let gxy = g[x] & g[y] & !bitxyn;
                            let gxn = g[x] & gn & !bitxyn;
                            let gyn = g[y] & gn & !bitxyn;
                            let (xy, xn, yn) = (
                                popcount(gxy) as i64,
                                popcount(gxn) as i64,
                                popcount(gyn) as i64,
                            );
                            let xyn = popcount(gxy & gxn & gyn) as i64;
                            extra += xy * xn * yn - xyn * (xy + xn + yn - 2);
                        }
                    }
                }
                self.count6[n] = self.count6[n - 1] + extra;
                if self.count6[n] > hi {
                    return true;
                }
            }
            if n == nmax && self.count6[n] < lo {
                return true;
            }
        }

        if s.bad7 && n >= 6 {
            // K_{3,3}: vertex n-1 may be assumed to be included.
            for x in (1..n - 1).rev() {
                if popcount(g[x] & g[n - 1]) >= 3
                    && (0..x).rev().any(|y| popcount(g[y] & g[x] & g[n - 1]) >= 3)
                {
                    return true;
                }
            }
            // K_{2,4}: it can't.
            for x in (1..n).rev() {
                if popcount(g[x]) >= 4 && (0..x).rev().any(|y| popcount(g[x] & g[y]) >= 4) {
                    return true;
                }
            }
        }

        if s.bad8 {
            // Cone of P4.
            if n >= 5 {
                for x in (0..n).rev() {
                    let gx = g[x];
                    let d = popcount(gx);
                    if d == 4 {
                        let mut w = gx;
                        let i1 = take(&mut w);
                        let i2 = take(&mut w);
                        let i3 = take(&mut w);
                        let i4 = first(w);
                        let ds = [i1, i2, i3, i4].map(|i| popcount(g[i] & gx));
                        if ds.iter().all(|&d| d > 0) && ds.iter().filter(|&&d| d >= 2).count() >= 2
                        {
                            return true;
                        }
                    } else if d > 4 {
                        let mut v = [0usize; 64];
                        let mut count = 0;
                        let mut w = gx;
                        while w != 0 {
                            let y = take(&mut w);
                            if popcount(g[y] & gx) >= 2 {
                                v[count] = y;
                                count += 1;
                            }
                        }
                        for i in (1..count).rev() {
                            for j in 0..i {
                                if g[v[i]] & bit(v[j]) != 0
                                    && popcount((g[v[i]] | g[v[j]]) & gx) >= 4
                                {
                                    return true;
                                }
                            }
                        }
                    }
                }
            }
            // K4 with a path of three edges between two of its vertices.
            if n >= 6 {
                for x in (1..n).rev() {
                    if popcount(g[x]) < 4 {
                        continue;
                    }
                    for y in (0..x).rev() {
                        if popcount(g[y]) < 4 || g[y] & bit(x) == 0 {
                            continue;
                        }
                        let mut gxy = g[x] & g[y];
                        while gxy != 0 {
                            let a = take(&mut gxy);
                            let mut gxya = gxy & g[a];
                            while gxya != 0 {
                                let b = take(&mut gxya);
                                let w = bit(x) | bit(y) | bit(a) | bit(b);
                                let mut gi = g[x] & !w;
                                let gj = g[y] & !w;
                                while gi != 0 {
                                    let i = take(&mut gi);
                                    if g[i] & gj != 0 {
                                        return true;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        false
    }
}
