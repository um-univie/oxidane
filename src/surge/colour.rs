// SPDX-License-Identifier: Apache-2.0
//
// Rust port of the vcolg and multig phases of surge 2.0 (surge.c: surgeproc,
// colourvertices, vscan, testvmax, colouredges, findegroup, escan, escan2,
// testemax, gotone, and the -R aromaticity test). The perceived-aromaticity
// filter has no counterpart in surge.c.
// surge is by Brendan McKay and Christoph Steinbeck, copyright Brendan McKay;
// this translation into Rust was modified from it. See src/surge/NOTICE.

//! Element colouring of each simple graph, then bond multiplicities.

use super::bits::{Set, after, bit, first, popcount, take};
use super::elements::{Element, Formula, MAX_FORMULA_TYPES};
use super::output::{Edge, Isomer, SmilesItem, atom_token};
use super::rings::{AromaticCycle, EdgeNumbers, aromatic_cycles, induced_cycles};
use super::{IsomerError, IsomerStats, Settings};
use crate::graph_algorithms::mol_canonization::mark_delocalized_resonance;
use crate::io::{SMILESParser, SmilesParseOptions};
use crate::molecule::aromaticity::default_aromaticity_model;
use crate::molecule::base::MoleculeCore;
use crate::molecule::bond::BondOrder;
use canonaut::structs::CanonautManager;
use rustc_hash::FxHashSet;
use std::cell::OnceCell;
use std::ops::ControlFlow;

const MAX_VGROUP: u128 = 10_000_000;

pub(crate) struct Phase<'a> {
    pub(crate) elements: &'a [Element],
    pub(crate) f: &'a Formula,
    s: &'a Settings,
    carbon: Option<usize>,
    pub(crate) stats: IsomerStats,
    manager: CanonautManager,

    pub(crate) n: usize,
    /// The enumerated graph with its labelling reversed, higher degrees first.
    pub(crate) g: [Set; 64],
    deg: [usize; 64],
    pub(crate) edges: Vec<Edge>,
    pub(crate) edge_number: Box<EdgeNumbers>,
    rings: Vec<Set>,
    six_rings: Vec<Set>,
    arom: Vec<AromaticCycle>,
    pub(crate) skeleton: OnceCell<Vec<SmilesItem>>,
    /// SMILES text per element-table entry and hydrogen count (0 to 15).
    pub(crate) atom_tokens: Vec<[([u8; 8], u8); 16]>,

    /// Non-identity elements of the vertex group, `n` entries each.
    vgroup: Vec<u32>,
    vgroup_size: usize,
    /// Non-identity elements of the edge group, `ne` entries each.
    egroup: Vec<u32>,
    egroup_size: usize,

    // Element data per colour index, so the scans need no table lookups.
    type_element: [usize; MAX_FORMULA_TYPES],
    type_valence: [i32; MAX_FORMULA_TYPES],
    type_coordination: [i32; MAX_FORMULA_TYPES],
    /// First alphabetic-format label of each colour's block of atoms.
    pub(crate) type_start: [usize; MAX_FORMULA_TYPES],

    pub(crate) colindex: [usize; 64],
    remain: [usize; MAX_FORMULA_TYPES],
    vprev: [i32; 64],
    maxcolindex: [usize; 64],
    pub(crate) vcol: [usize; 64],
    coordination: [i32; 64],
    pub(crate) hyd: [i32; 64],
    need_coord_test: bool,

    // The bonds as parallel arrays for escan; indices are masked to the
    // array size, which removes the bounds checks.
    ne: usize,
    ex: [u8; MAX_EDGES],
    ey: [u8; MAX_EDGES],
    emax: [i32; MAX_EDGES],
    mate1: [i32; MAX_EDGES],
    mate2: [i32; MAX_EDGES],
    pub(crate) mult: [i32; MAX_EDGES],
    eprev: [i32; MAX_EDGES],

    singles: Vec<Set>,
    parents: Vec<i32>,

    // AromaticDedup::Perceived: bonds that lie on a cycle; the vertex parts
    // of the colour-preserving automorphisms, `n` entries each, alongside
    // `egroup`; and the keys seen so far under the current colouring.
    cycle_edges: u128,
    cgroup: Vec<u32>,
    seen: FxHashSet<Box<[u8]>>,
    smiles: Vec<u8>,
    key: Vec<u8>,
    best: Vec<u8>,
}

/// surge's MAXNE: twice the 64-atom limit.
const MAX_EDGES: usize = 128;
const EDGE_MASK: usize = MAX_EDGES - 1;

impl<'a> Phase<'a> {
    pub(crate) fn ne_count(&self) -> usize {
        self.ne
    }
    pub(crate) fn new(
        elements: &'a [Element],
        f: &'a Formula,
        s: &'a Settings,
        carbon: Option<usize>,
    ) -> Self {
        let mut type_element = [0; MAX_FORMULA_TYPES];
        let mut type_valence = [0; MAX_FORMULA_TYPES];
        let mut type_coordination = [0; MAX_FORMULA_TYPES];
        let mut type_start = [0; MAX_FORMULA_TYPES];
        for k in 1..f.types.len() {
            type_start[k] = type_start[k - 1] + f.counts[k - 1];
        }
        for (k, &t) in f.types.iter().enumerate() {
            type_element[k] = t;
            type_valence[k] = elements[t].valence as i32;
            type_coordination[k] = elements[t].max_coordination as i32;
        }
        Self {
            elements,
            f,
            s,
            carbon,
            stats: IsomerStats::default(),
            manager: CanonautManager::new(f.atoms),
            n: 0,
            g: [0; 64],
            deg: [0; 64],
            edges: Vec::new(),
            edge_number: Box::new([[0; 64]; 64]),
            rings: Vec::new(),
            six_rings: Vec::new(),
            arom: Vec::new(),
            skeleton: OnceCell::new(),
            atom_tokens: elements
                .iter()
                .map(|e| std::array::from_fn(|h| atom_token(e, h)))
                .collect(),
            vgroup: Vec::new(),
            vgroup_size: 1,
            egroup: Vec::new(),
            egroup_size: 1,
            type_element,
            type_valence,
            type_coordination,
            type_start,
            colindex: [0; 64],
            remain: [0; MAX_FORMULA_TYPES],
            vprev: [-1; 64],
            maxcolindex: [0; 64],
            vcol: [0; 64],
            coordination: [0; 64],
            hyd: [0; 64],
            need_coord_test: false,
            ne: 0,
            ex: [0; MAX_EDGES],
            ey: [0; MAX_EDGES],
            emax: [0; MAX_EDGES],
            mate1: [-1; MAX_EDGES],
            mate2: [-1; MAX_EDGES],
            mult: [0; MAX_EDGES],
            eprev: [-1; MAX_EDGES],
            singles: Vec::new(),
            parents: Vec::new(),
            cycle_edges: 0,
            cgroup: Vec::new(),
            seen: FxHashSet::default(),
            smiles: Vec::new(),
            key: Vec::new(),
            best: Vec::new(),
        }
    }

    /// surge's `surgeproc`, called for each enumerated graph.
    pub(crate) fn process<V: FnMut(&Isomer<'_>) -> ControlFlow<()>>(
        &mut self,
        rows: &[usize],
        visitor: &mut V,
    ) -> Result<ControlFlow<()>, IsomerError> {
        let n = rows.len();
        let mut buf = [0; 64];
        let gin = super::bits::rows_of(rows, &mut buf);
        self.stats.graphs += 1;
        let (mut n1, mut n12, mut n34, mut n4) = (0, 0, 0, 0);
        for &row in gin {
            match popcount(row) {
                1 => {
                    n1 += 1;
                    n12 += 1;
                }
                2 => n12 += 1,
                3 => n34 += 1,
                _ => {
                    n34 += 1;
                    n4 += 1;
                }
            }
        }
        let f = self.f;
        if n > 1 && (n1 < f.min1 || n12 < f.min12 || n34 > f.max34 || n4 > f.max4) {
            return Ok(ControlFlow::Continue(()));
        }
        if self.s.planar && !super::planarity::is_planar(gin) {
            return Ok(ControlFlow::Continue(()));
        }
        self.stats.graphs_accepted += 1;

        // Reverse the labelling to put higher degrees first.
        self.n = n;
        for i in 0..n {
            let mut w = gin[n - i - 1];
            let mut pw = 0;
            while w != 0 {
                let j = take(&mut w);
                pw |= bit(n - j - 1);
            }
            self.g[i] = pw;
        }
        let g = &self.g[..n];
        self.edges.clear();
        for i in 0..n {
            self.deg[i] = popcount(g[i]) as usize;
            let mut w = g[i] & after(i);
            while w != 0 {
                let j = take(&mut w);
                let e = self.edges.len();
                self.edges.push(Edge {
                    x: i,
                    y: j,
                    max_mult: self.s.max_bond,
                    allene_mate1: -1,
                    allene_mate2: -1,
                    xy: bit(i) | bit(j),
                });
                self.edge_number[i][j] = e as u8;
                self.edge_number[j][i] = e as u8;
            }
        }
        let ne = self.edges.len();
        let s = self.s;
        if ne > 64 && (s.need_rings || s.aromatic) {
            return Err(IsomerError::TooManyEdgesForRings);
        }
        if s.need_rings {
            induced_cycles(g, &self.edge_number, &mut self.rings);
        } else {
            self.rings.clear();
        }
        if let Some((lo, _)) = s.carbon_rings {
            self.six_rings.clear();
            self.six_rings
                .extend(self.rings.iter().filter(|&&r| popcount(r) == 6));
            if (self.six_rings.len() as i64) < lo {
                return Ok(ControlFlow::Continue(()));
            }
        }
        if s.aromatic {
            aromatic_cycles(g, &self.edge_number, &mut self.arom);
        }
        if s.perceived {
            self.cycle_edges = cycle_edges(g, &self.edge_number);
        }
        self.apply_bad_lists();
        self.ne = ne;
        for (k, e) in self.edges.iter().enumerate() {
            self.ex[k] = e.x as u8;
            self.ey[k] = e.y as u8;
            self.emax[k] = e.max_mult;
            self.mate1[k] = e.allene_mate1;
            self.mate2[k] = e.allene_mate2;
        }
        self.skeleton = OnceCell::new();
        self.colour_vertices(visitor)
    }

    fn apply_bad_lists(&mut self) {
        let s = self.s;
        let (rings, edges, g, n) = (&self.rings, &mut self.edges, &self.g, self.n);
        let en = &self.edge_number;
        if s.bad1 {
            for &ring in rings {
                let mut cyc = ring;
                if popcount(cyc) <= 7 {
                    while cyc != 0 {
                        let j = take(&mut cyc);
                        if edges[j].max_mult == 2 {
                            edges[j].max_mult = 1;
                        }
                    }
                }
            }
        }
        let count = rings.len();
        if s.bad2 {
            for i in 0..count.saturating_sub(1) {
                let isize = popcount(rings[i]);
                if isize > 6 {
                    continue;
                }
                for j in i + 1..count {
                    let jsize = popcount(rings[j]);
                    if jsize > 6 {
                        continue;
                    }
                    let w = rings[i] & rings[j];
                    if popcount(w) != 1 {
                        continue;
                    }
                    if isize * jsize <= 15 {
                        edges[first(w)].max_mult = 0;
                    }
                    if isize + jsize <= 9 {
                        let wxy = edges[first(w)].xy;
                        let mut ww = (rings[i] | rings[j]) & !w;
                        while ww != 0 {
                            let k = take(&mut ww);
                            if edges[k].xy & wxy != 0 {
                                edges[k].max_mult = 0;
                            }
                        }
                    }
                }
            }
        }
        if s.bad3 {
            for i in 0..count.saturating_sub(1) {
                let isize = popcount(rings[i]);
                if isize == 3 || isize > 6 {
                    continue;
                }
                for j in i + 1..count {
                    let jsize = popcount(rings[j]);
                    if jsize == 3 || jsize > 6 || isize + jsize == 12 {
                        continue;
                    }
                    let w = rings[i] & rings[j];
                    if popcount(w) != 2 {
                        continue;
                    }
                    let mut ww = w;
                    let k = take(&mut ww);
                    let k2 = first(ww);
                    edges[k].max_mult = 0;
                    edges[k2].max_mult = 0;
                    let wxy = edges[k].xy ^ edges[k2].xy;
                    let mut ww = (rings[i] | rings[j]) & !w;
                    while ww != 0 {
                        let k = take(&mut ww);
                        if edges[k].xy & wxy != 0 {
                            edges[k].max_mult = 0;
                        }
                    }
                }
            }
        }
        if s.bad4 {
            for i in 0..count.saturating_sub(1) {
                if popcount(rings[i]) != 6 {
                    continue;
                }
                for j in i + 1..count {
                    if popcount(rings[j]) != 6 {
                        continue;
                    }
                    let mut w = rings[i] & rings[j];
                    if popcount(w) != 3 {
                        continue;
                    }
                    let mut ww = rings[i] | rings[j];
                    let e1 = take(&mut w);
                    let e2 = take(&mut w);
                    let e3 = first(w);
                    let wxy = edges[e1].xy ^ edges[e2].xy ^ edges[e3].xy;
                    while ww != 0 {
                        let k = take(&mut ww);
                        if edges[k].xy & wxy != 0 {
                            edges[k].max_mult = 0;
                        }
                    }
                }
            }
        }
        let mate = |edges: &mut [Edge], e1: usize, e2: usize| {
            if edges[e2].allene_mate1 < 0 {
                if e1 < e2 {
                    edges[e2].allene_mate1 = e1 as i32;
                } else {
                    edges[e1].allene_mate1 = e2 as i32;
                }
            } else if e1 < e2 {
                edges[e2].allene_mate2 = e1 as i32;
            } else {
                edges[e1].allene_mate2 = e2 as i32;
            }
        };
        if s.bad5 {
            for i in 0..n {
                if popcount(g[i]) == 2 {
                    let x = first(g[i]);
                    let y = first(g[i] & !bit(x));
                    mate(edges, en[i][x] as usize, en[i][y] as usize);
                }
            }
        }
        if s.bad6 {
            let cycle8 = rings
                .iter()
                .filter(|&&r| popcount(r) <= 8)
                .fold(0, |a, &r| a | r);
            for i in 0..n {
                if popcount(g[i]) == 2 {
                    let x = first(g[i]);
                    let y = first(g[i] & !bit(x));
                    let e1 = en[i][x] as usize;
                    if bit(e1) & cycle8 == 0 {
                        continue;
                    }
                    mate(edges, e1, en[i][y] as usize);
                }
            }
        }
    }

    /// surge's `colourvertices`.
    fn colour_vertices<V: FnMut(&Isomer<'_>) -> ControlFlow<()>>(
        &mut self,
        visitor: &mut V,
    ) -> Result<ControlFlow<()>, IsomerError> {
        let n = self.n;
        let mut weight = [0u32; 64];
        for i in 0..n {
            self.vprev[i] = -1;
            weight[i] = (n * self.deg[i]) as u32;
        }
        for i in 0..n {
            if self.deg[i] != 1 {
                continue;
            }
            if let Some(j) = (0..i).rev().find(|&j| self.g[j] == self.g[i]) {
                self.vprev[i] = j as i32;
                weight[i] = weight[j] + 1;
            }
        }
        let mut rows = [0usize; 64];
        for (r, &g) in rows.iter_mut().zip(&self.g[..n]) {
            *r = (g >> (64 - usize::BITS)) as usize;
        }
        let group = self
            .manager
            .automorphism_group(&rows[..n], Some(&weight[..n]));
        let order = group
            .order()
            .filter(|&o| o <= MAX_VGROUP)
            .ok_or(IsomerError::GroupTooLarge)?;
        self.vgroup_size = order as usize;

        for (r, &c) in self.remain.iter_mut().zip(&self.f.counts) {
            *r = c;
        }
        for i in 0..n {
            self.maxcolindex[i] = self.f.max_type[self.deg[i]];
        }
        if self.vgroup_size == 1 {
            return Ok(self.vscan(0, visitor));
        }
        self.vgroup.clear();
        let mut first_element = true;
        let _ = group.for_each_element(|p| {
            if first_element {
                first_element = false; // the identity
            } else {
                self.vgroup.extend_from_slice(p);
            }
            ControlFlow::Continue(())
        });
        if self.f.types.len() == 1 {
            self.colindex[..n].fill(0);
            self.stats.coloured_graphs += 1;
            return Ok(self.colour_edges(visitor));
        }
        let orbits = self.manager.orbits();
        let mut j = n;
        for (i, &o) in orbits.iter().enumerate().take(n) {
            let o = o as usize;
            if o < i && o < j {
                j = o;
            }
        }
        for i in j + 1..n {
            if orbits[i] as usize == j {
                self.vprev[i] = j as i32;
            }
        }
        Ok(self.vscan(0, visitor))
    }

    fn test_vmax(&self) -> bool {
        let n = self.n;
        let mut off = 0;
        while off < self.vgroup.len() {
            let gp = &self.vgroup[off..off + n];
            off += n;
            for i in 0..n {
                let j = gp[i] as usize & 63;
                if self.colindex[j] > self.colindex[i] {
                    return false;
                } else if self.colindex[j] < self.colindex[i] {
                    break;
                }
            }
        }
        true
    }

    fn vscan<V: FnMut(&Isomer<'_>) -> ControlFlow<()>>(
        &mut self,
        level: usize,
        visitor: &mut V,
    ) -> ControlFlow<()> {
        if level == self.n {
            if self.vgroup_size == 1 || self.test_vmax() {
                self.stats.coloured_graphs += 1;
                return self.colour_edges(visitor);
            }
            return ControlFlow::Continue(());
        }
        let mut max = self.maxcolindex[level];
        if self.vprev[level] >= 0 {
            max = max.min(self.colindex[self.vprev[level] as usize]);
        }
        let mut k = 0;
        while k <= max {
            if self.remain[k] != 0 {
                self.colindex[level] = k;
                self.remain[k] -= 1;
                let flow = self.vscan(level + 1, visitor);
                self.remain[k] += 1;
                flow?;
            }
            k += 1;
        }
        ControlFlow::Continue(())
    }

    /// surge's `colouredges`.
    fn colour_edges<V: FnMut(&Isomer<'_>) -> ControlFlow<()>>(
        &mut self,
        visitor: &mut V,
    ) -> ControlFlow<()> {
        let n = self.n;
        let ne = self.ne;
        let mut need_test = false;
        for i in 0..n {
            let k = self.colindex[i];
            let valence = self.type_valence[k];
            let coordination = self.type_coordination[k];
            let hyd = valence - self.deg[i] as i32;
            self.vcol[i] = self.type_element[k];
            self.coordination[i] = coordination;
            self.hyd[i] = hyd;
            need_test |= valence > coordination || (valence > 4 && hyd > 0);
        }
        self.need_coord_test = need_test;
        // Kekulé partners share the graph and the colouring, so the filter
        // need only remember molecules of this colouring.
        self.seen.clear();
        let needed = (self.f.valence_sum - self.f.hydrogens) as i64 / 2 - ne as i64;
        if ne == 0 && needed > 0 {
            return ControlFlow::Continue(());
        }
        if let Some((lo, hi)) = self.s.carbon_rings {
            let mut cc: Set = 0;
            for (i, e) in self.edges.iter().enumerate() {
                if Some(self.vcol[e.x]) == self.carbon && Some(self.vcol[e.y]) == self.carbon {
                    cc |= bit(i);
                }
            }
            let rings = self.six_rings.iter().filter(|&&r| r & !cc == 0).count() as i64;
            if rings < lo || rings > hi {
                return ControlFlow::Continue(());
            }
        }
        if needed == 0 {
            return self.got_one(0, visitor);
        }
        let needed = needed as i32;
        self.eprev[..ne].fill(-1);
        for i in 0..n {
            if self.deg[i] != 1 {
                continue;
            }
            if let Some(j) = (0..i)
                .rev()
                .find(|&j| self.g[i] == self.g[j] && self.vcol[j] == self.vcol[i])
            {
                let k = first(self.g[i]);
                self.eprev[self.edge_number[i][k] as usize] = self.edge_number[j][k] as i32;
            }
        }
        if self.vgroup_size == 1 {
            self.egroup_size = 1;
        } else {
            self.find_egroup();
        }
        self.mult[..ne].fill(0);
        if self.egroup_size == 1 && needed == 1 {
            for i in 0..ne {
                let (x, y) = (self.ex[i] as usize & 63, self.ey[i] as usize & 63);
                if self.eprev[i] < 0 && self.emax[i] >= 1 && self.hyd[x] > 0 && self.hyd[y] > 0 {
                    self.mult[i] = 1;
                    self.hyd[x] -= 1;
                    self.hyd[y] -= 1;
                    let flow = self.got_one(ne, visitor);
                    self.hyd[x] += 1;
                    self.hyd[y] += 1;
                    self.mult[i] = 0;
                    flow?;
                }
            }
            return ControlFlow::Continue(());
        }
        if self.s.bad5 || self.s.bad6 {
            self.escan::<true, V>(0, needed, visitor)
        } else {
            self.escan::<false, V>(0, needed, visitor)
        }
    }

    fn find_egroup(&mut self) {
        let n = self.n;
        let ne = self.ne;
        self.egroup.clear();
        self.cgroup.clear();
        self.egroup.reserve(self.vgroup.len() / n.max(1) * ne);
        for gp in self.vgroup.chunks_exact(n) {
            if (0..n).all(|i| self.vcol[gp[i] as usize & 63] == self.vcol[i]) {
                if self.s.perceived {
                    self.cgroup.extend_from_slice(gp);
                }
                let (ex, ey, en) = (&self.ex[..ne], &self.ey[..ne], &self.edge_number);
                self.egroup.extend(ex.iter().zip(ey).map(|(&x, &y)| {
                    en[gp[x as usize] as usize & 63][gp[y as usize] as usize & 63] as u32
                }));
            }
        }
        let len = self.egroup.len();
        self.egroup_size = 1 + len / ne.max(1);
    }

    fn test_emax(&mut self, level: usize) -> bool {
        let ne = self.ne;
        self.mult[level..ne].fill(0);
        let mult = &self.mult[..ne];
        // Step by offset: chunks_exact would divide on every call.
        let mut off = 0;
        while off < self.egroup.len() {
            let gp = &self.egroup[off..off + ne];
            off += ne;
            for i in 0..ne {
                let j = gp[i] as usize & EDGE_MASK;
                if self.mult[j] > mult[i] {
                    return false;
                } else if self.mult[j] < mult[i] {
                    break;
                }
            }
        }
        true
    }

    /// surge's `escan`, or `escan2` (allene checks) when `ALLENE`.
    fn escan<const ALLENE: bool, V: FnMut(&Isomer<'_>) -> ControlFlow<()>>(
        &mut self,
        level: usize,
        needed: i32,
        visitor: &mut V,
    ) -> ControlFlow<()> {
        if needed == 0 {
            if self.egroup_size > 1 && !self.test_emax(level) {
                return ControlFlow::Continue(());
            }
            return self.got_one(level, visitor);
        }
        // ceil(needed / max_bond) with max_bond 1 or 2, without a division.
        let shift = (self.s.max_bond == 2) as i32;
        let max_level = self.ne as i32 + 1 - ((needed + shift) >> shift);
        let mut lev = level;
        while (lev as i32) < max_level {
            let l = lev & EDGE_MASK;
            let (x, y) = (self.ex[l] as usize & 63, self.ey[l] as usize & 63);
            let mut max = self.emax[l].min(needed).min(self.hyd[x]).min(self.hyd[y]);
            let prev = self.eprev[l];
            if prev >= 0 {
                max = max.min(self.mult[prev as usize & EDGE_MASK]);
            }
            if ALLENE {
                let (m1, m2) = (self.mate1[l], self.mate2[l]);
                if (m1 >= 0 && self.mult[m1 as usize & EDGE_MASK] >= 1)
                    || (m2 >= 0 && self.mult[m2 as usize & EDGE_MASK] >= 1)
                {
                    max = 0;
                }
            }
            // A plain counter: `1..=max` iterates measurably slower here.
            let mut k = 1;
            while k <= max {
                self.mult[l] = k;
                self.hyd[x] -= k;
                self.hyd[y] -= k;
                let flow = self.escan::<ALLENE, V>(lev + 1, needed - k, visitor);
                self.hyd[x] += k;
                self.hyd[y] += k;
                if flow.is_break() {
                    self.mult[l] = 0;
                    return flow;
                }
                k += 1;
            }
            self.mult[l] = 0;
            lev += 1;
        }
        ControlFlow::Continue(())
    }

    /// surge's `gotone`: a completed molecule.
    fn got_one<V: FnMut(&Isomer<'_>) -> ControlFlow<()>>(
        &mut self,
        level: usize,
        visitor: &mut V,
    ) -> ControlFlow<()> {
        let ne = self.ne;
        if level < ne {
            self.mult[level..ne].fill(0);
        }
        if self.need_coord_test {
            for i in 0..self.n {
                let total = self.deg[i] as i32 + self.hyd[i];
                if total > self.coordination[i] || (total > 4 && self.hyd[i] > 0) {
                    return ControlFlow::Continue(());
                }
            }
        }
        self.stats.molecules_before_aromatic += 1;
        if self.s.aromatic && self.aromatic_duplicate() {
            return ControlFlow::Continue(());
        }
        if self.s.perceived && self.perceived_duplicate() {
            return ControlFlow::Continue(());
        }
        self.stats.molecules += 1;
        visitor(&Isomer { phase: self })
    }

    /// Whether a molecule with the same perceived structure came earlier
    /// under this colouring.
    ///
    /// Two molecules of one colouring have the same canonical SMILES exactly
    /// when an automorphism of the coloured graph maps one's bonds (delocalized,
    /// or single/double/triple) and hydrogen counts onto the other's. The
    /// delocalized bonds are those the canonical labelling gives one colour
    /// ([`mark_delocalized_resonance`]): the aromatic ones and the bonds outside
    /// the aromatic rings that alternate with them, such as the shared bond of
    /// two fused rings with an aromatic perimeter. So the key is that labelling,
    /// maximized over the automorphisms, and no canonical form is needed. Most molecules are
    /// settled before perception, by [`Self::may_have_partner`].
    fn perceived_duplicate(&mut self) -> bool {
        if !self.may_have_partner() {
            return false;
        }
        let (n, ne) = (self.n, self.ne);
        let mut smiles = std::mem::take(&mut self.smiles);
        smiles.clear();
        Isomer { phase: self }.write_smiles(&mut smiles);
        let options = SmilesParseOptions {
            aromaticity: Some(default_aromaticity_model()),
            check_valence: false,
            ring_closure_after_branch: false,
        };
        let molecule = std::str::from_utf8(&smiles)
            .ok()
            .and_then(|text| SMILESParser::parse_smiles_single_with(text, options).ok());
        self.smiles = smiles;
        // A molecule oxidane cannot read is kept rather than lost.
        let Some(mut molecule) = molecule else {
            return false;
        };
        mark_delocalized_resonance(&mut molecule);
        let mut at = [0usize; 64];
        for (index, v) in (Isomer { phase: self }).smiles_atom_order().enumerate() {
            at[v] = index;
        }
        let mut key = std::mem::take(&mut self.key);
        key.clear();
        let mut aromatic = false;
        for k in 0..ne {
            let label =
                match molecule.get_bond_order(at[self.ex[k] as usize], at[self.ey[k] as usize]) {
                    BondOrder::Single => 1,
                    BondOrder::Double => 2,
                    BondOrder::Triple => 3,
                    BondOrder::Aromatic => {
                        aromatic = true;
                        4
                    }
                    _ => 5,
                };
            key.push(label);
        }
        // Without an aromatic bond the labels are the bond orders, which no
        // other molecule of this colouring shares.
        if !aromatic {
            self.key = key;
            return false;
        }
        key.extend(self.hyd[..n].iter().map(|&h| h as u8));
        let mut best = std::mem::take(&mut self.best);
        best.clear();
        best.extend_from_slice(&key);
        let mut image = [0u8; MAX_EDGES + 64];
        // The group buffers are stale when the group is trivial.
        let group = if self.egroup_size > 1 {
            self.egroup.len() / ne
        } else {
            0
        };
        let pairs = self
            .egroup
            .chunks_exact(ne)
            .zip(self.cgroup.chunks_exact(n))
            .take(group);
        for (ep, vp) in pairs {
            for i in 0..ne {
                image[i] = key[ep[i] as usize];
            }
            for i in 0..n {
                image[ne + i] = key[ne + vp[i] as usize];
            }
            if image[..ne + n] > best[..] {
                best.copy_from_slice(&image[..ne + n]);
            }
        }
        let duplicate = !self.seen.insert(best.as_slice().into());
        self.key = key;
        self.best = best;
        duplicate
    }

    /// Whether some other bond assignment of this colouring could have the
    /// same perceived structure.
    ///
    /// Such a partner differs from this molecule only on ring bonds and
    /// gives every atom the same total bond order, so each atom where they
    /// differ has a ring bond the partner lowers (order at least two here)
    /// and another it raises (order at most two). Atoms without both are
    /// peeled off, with their bonds, until nothing changes; if no bond
    /// remains there is no partner.
    fn may_have_partner(&self) -> bool {
        let (n, ne) = (self.n, self.ne);
        let mut active = self.cycle_edges;
        if !(0..ne).any(|k| self.mult[k] > 0 && active >> k & 1 == 1) {
            return false;
        }
        loop {
            let mut alive: Set = 0;
            for v in 0..n {
                let (mut lower, mut raise, mut lower_edge, mut raise_edge) = (0, 0, 0, 0);
                let mut w = self.g[v];
                while w != 0 {
                    let u = take(&mut w);
                    let k = self.edge_number[v][u] as usize;
                    if active >> k & 1 == 0 {
                        continue;
                    }
                    if self.mult[k] >= 1 {
                        lower += 1;
                        lower_edge = k;
                    }
                    if self.mult[k] <= 1 {
                        raise += 1;
                        raise_edge = k;
                    }
                }
                if lower > 0 && raise > 0 && !(lower == 1 && raise == 1 && lower_edge == raise_edge)
                {
                    alive |= bit(v);
                }
            }
            let mut next = 0u128;
            for k in 0..ne {
                if active >> k & 1 == 1
                    && alive & bit(self.ex[k] as usize) != 0
                    && alive & bit(self.ey[k] as usize) != 0
                {
                    next |= 1 << k;
                }
            }
            if next == active {
                return active != 0;
            }
            active = next;
        }
    }

    /// surge's `largermult`.
    fn larger_mult(&self, singles: Set, doubles: Set) -> bool {
        let ne = self.ne;
        let mut new_mult = [0i32; MAX_EDGES];
        for i in 0..ne {
            new_mult[i] = if singles & bit(i) != 0 {
                0
            } else if doubles & bit(i) != 0 {
                1
            } else {
                self.mult[i]
            };
        }
        for gp in self.egroup.chunks_exact(ne) {
            for i in 0..ne {
                let j = gp[i] as usize;
                if new_mult[j] > self.mult[i] {
                    return true;
                } else if new_mult[j] < self.mult[i] {
                    break;
                }
            }
        }
        false
    }

    /// surge's `arom_check_duplicate` and `is_not_maximal`.
    fn aromatic_duplicate(&mut self) -> bool {
        let (mut singles, mut doubles) = (0, 0);
        for (i, e) in self.edges.iter().enumerate() {
            if Some(self.vcol[e.x]) == self.carbon && Some(self.vcol[e.y]) == self.carbon {
                match self.mult[i] {
                    0 => singles |= bit(i),
                    1 => doubles |= bit(i),
                    _ => {}
                }
            }
        }
        let all_cc = singles | doubles;
        let mut list = std::mem::take(&mut self.singles);
        let mut parents = std::mem::take(&mut self.parents);
        list.clear();
        parents.clear();
        list.push(singles);
        parents.push(-1);
        let mut tail = 0;
        let mut result = false;
        'search: while tail < list.len() {
            let parent = parents[tail];
            let sing = list[tail];
            tail += 1;
            let doub = all_cc ^ sing;
            for (ci, c) in self.arom.iter().enumerate() {
                if ci as i32 == parent {
                    continue;
                }
                let aromatic = (c.odd & !sing == 0 && c.even & !doub == 0)
                    || (c.odd & !doub == 0 && c.even & !sing == 0);
                if !aromatic {
                    continue;
                }
                let new_sing = if c.odd & !sing != 0 {
                    (sing | c.odd) & !c.even
                } else {
                    (sing | c.even) & !c.odd
                };
                if list.contains(&new_sing) {
                    continue;
                }
                if new_sing < singles
                    || (self.egroup_size > 1 && self.larger_mult(new_sing, all_cc ^ new_sing))
                {
                    result = true;
                    break 'search;
                }
                parents.push(ci as i32);
                list.push(new_sing);
            }
        }
        self.singles = list;
        self.parents = parents;
        result
    }
}

/// The bonds of `g` that lie on a cycle (are not bridges), by bond number.
fn cycle_edges(g: &[Set], en: &EdgeNumbers) -> u128 {
    fn visit(
        g: &[Set],
        en: &EdgeNumbers,
        v: usize,
        parent: usize,
        clock: &mut usize,
        disc: &mut [usize; 64],
        low: &mut [usize; 64],
        bridges: &mut u128,
    ) {
        *clock += 1;
        disc[v] = *clock;
        low[v] = *clock;
        let mut w = g[v];
        while w != 0 {
            let u = take(&mut w);
            if u == parent {
                continue;
            }
            if disc[u] == 0 {
                visit(g, en, u, v, clock, disc, low, bridges);
                low[v] = low[v].min(low[u]);
                if low[u] > disc[v] {
                    *bridges |= 1 << en[v][u];
                }
            } else {
                low[v] = low[v].min(disc[u]);
            }
        }
    }
    let n = g.len();
    let (mut disc, mut low, mut bridges, mut clock) = ([0; 64], [0; 64], 0u128, 0);
    let mut all = 0u128;
    for v in 0..n {
        let mut w = g[v] & after(v);
        while w != 0 {
            all |= 1 << en[v][take(&mut w)];
        }
    }
    for v in 0..n {
        if disc[v] == 0 {
            visit(
                g,
                en,
                v,
                usize::MAX,
                &mut clock,
                &mut disc,
                &mut low,
                &mut bridges,
            );
        }
    }
    all & !bridges
}
