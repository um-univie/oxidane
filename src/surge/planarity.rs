// SPDX-License-Identifier: Apache-2.0
//
// Planarity test for surge's -P. The reduction step is a Rust port of
// isplanar in surge 2.0 (surge.c); surge is by Brendan McKay and Christoph
// Steinbeck, copyright Brendan McKay, and this translation was modified from
// it (see src/surge/NOTICE). In place of surge's planarity.c the remaining
// graph is tested with the left-right planarity criterion of de Fraysseix and
// Rosenstiehl, following U. Brandes, "The Left-Right Planarity Test" (2009).

//! Planarity of connected simple graphs with at most 64 vertices.

use super::bits::{Set, bit, first, popcount, take};

const NONE: usize = usize::MAX;

/// Whether the connected graph with rows `g` is planar (surge's `isplanar`).
pub(crate) fn is_planar(g: &[Set]) -> bool {
    let n = g.len();
    let mut h = [0 as Set; 64];
    h[..n].copy_from_slice(g);
    let mut queue: Set = 0;
    let mut ne = 0;
    for (i, &row) in g.iter().enumerate() {
        let d = popcount(row) as usize;
        ne += d;
        if d <= 2 {
            queue |= bit(i);
        }
    }
    ne /= 2;
    let mut nv = n;
    // Remove degree-1 vertices and smooth degree-2 ones; neither changes
    // planarity. Stop once the cycle rank alone proves planarity.
    while queue != 0 && ne >= nv + 3 {
        let i = take(&mut queue);
        match popcount(h[i]) {
            1 => {
                let j = first(h[i]);
                h[i] = 0;
                h[j] &= !bit(i);
                nv -= 1;
                ne -= 1;
                queue |= bit(j);
            }
            2 => {
                let j = first(h[i]);
                let k = first(h[i] & !bit(j));
                h[i] = 0;
                h[j] &= !bit(i);
                h[k] &= !bit(i);
                nv -= 1;
                if h[j] & bit(k) != 0 {
                    ne -= 2;
                    queue |= bit(j) | bit(k);
                } else {
                    ne -= 1;
                    h[j] |= bit(k);
                    h[k] |= bit(j);
                }
            }
            _ => {}
        }
    }
    // A connected graph with cycle rank at most 3 contains no subdivided
    // K5 or K3,3 (cycle ranks 6 and 4).
    if ne <= nv + 2 {
        return true;
    }
    if nv == 5 && ne <= 9 {
        return true;
    }
    if ne > 3 * nv - 6 {
        return false;
    }
    let mut label = [NONE; 64];
    let mut rows = Vec::with_capacity(nv);
    for i in 0..n {
        if h[i] != 0 {
            label[i] = rows.len();
            rows.push(h[i]);
        }
    }
    let mut adjacency: Vec<Vec<usize>> = Vec::with_capacity(nv);
    for row in &rows {
        let mut w = *row;
        let mut list = Vec::new();
        while w != 0 {
            list.push(label[take(&mut w)]);
        }
        adjacency.push(list);
    }
    LeftRight::new(&adjacency).planar()
}

/// An interval of return edges, by edge id; `NONE` when empty.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Interval {
    low: usize,
    high: usize,
}
impl Interval {
    const EMPTY: Self = Self {
        low: NONE,
        high: NONE,
    };
    fn is_empty(&self) -> bool {
        self.low == NONE && self.high == NONE
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct ConflictPair {
    left: Interval,
    right: Interval,
}
impl ConflictPair {
    const EMPTY: Self = Self {
        left: Interval::EMPTY,
        right: Interval::EMPTY,
    };
    fn swap(&mut self) {
        std::mem::swap(&mut self.left, &mut self.right);
    }
}

/// State of the left-right test. Edges are numbered once oriented by the
/// first depth-first search; `source`/`target` give that orientation.
struct LeftRight<'a> {
    adjacency: &'a [Vec<usize>],
    height: Vec<usize>,
    parent_edge: Vec<usize>,
    source: Vec<usize>,
    target: Vec<usize>,
    lowpt: Vec<usize>,
    lowpt2: Vec<usize>,
    nesting: Vec<usize>,
    /// Outgoing oriented edges of each vertex, sorted by nesting depth.
    out: Vec<Vec<usize>>,
    lowpt_edge: Vec<usize>,
    reference: Vec<usize>,
    stack_bottom: Vec<usize>,
    stack: Vec<ConflictPair>,
}

impl<'a> LeftRight<'a> {
    fn new(adjacency: &'a [Vec<usize>]) -> Self {
        let n = adjacency.len();
        Self {
            adjacency,
            height: vec![NONE; n],
            parent_edge: vec![NONE; n],
            source: Vec::new(),
            target: Vec::new(),
            lowpt: Vec::new(),
            lowpt2: Vec::new(),
            nesting: Vec::new(),
            out: vec![Vec::new(); n],
            lowpt_edge: Vec::new(),
            reference: Vec::new(),
            stack_bottom: Vec::new(),
            stack: Vec::new(),
        }
    }

    fn planar(mut self) -> bool {
        let n = self.adjacency.len();
        // Orient by depth-first search, recording edge ids per ordered pair.
        let mut edge_of = vec![vec![NONE; n]; n];
        for root in 0..n {
            if self.height[root] == NONE {
                self.height[root] = 0;
                self.orient(root, &mut edge_of);
            }
        }
        let m = self.source.len();
        for v in 0..n {
            let nesting = &self.nesting;
            self.out[v].sort_by_key(|&e| nesting[e]);
        }
        self.lowpt_edge = vec![NONE; m];
        self.reference = vec![NONE; m];
        self.stack_bottom = vec![NONE; m];
        for root in 0..n {
            if self.parent_edge[root] == NONE && !self.test(root) {
                return false;
            }
        }
        true
    }

    fn orient(&mut self, v: usize, edge_of: &mut [Vec<usize>]) {
        let e = self.parent_edge[v];
        for idx in 0..self.adjacency[v].len() {
            let w = self.adjacency[v][idx];
            if edge_of[v][w] != NONE || edge_of[w][v] != NONE {
                continue;
            }
            let vw = self.source.len();
            edge_of[v][w] = vw;
            self.source.push(v);
            self.target.push(w);
            self.lowpt.push(self.height[v]);
            self.lowpt2.push(self.height[v]);
            self.nesting.push(0);
            self.out[v].push(vw);
            if self.height[w] == NONE {
                self.parent_edge[w] = vw;
                self.height[w] = self.height[v] + 1;
                self.orient(w, edge_of);
            } else {
                self.lowpt[vw] = self.height[w];
            }
            self.nesting[vw] = 2 * self.lowpt[vw] + usize::from(self.lowpt2[vw] < self.height[v]);
            if e != NONE {
                let (lv, l2v) = (self.lowpt[vw], self.lowpt2[vw]);
                if lv < self.lowpt[e] {
                    self.lowpt2[e] = self.lowpt[e].min(l2v);
                    self.lowpt[e] = lv;
                } else if lv > self.lowpt[e] {
                    self.lowpt2[e] = self.lowpt2[e].min(lv);
                } else {
                    self.lowpt2[e] = self.lowpt2[e].min(l2v);
                }
            }
        }
    }

    fn top(&self) -> Option<ConflictPair> {
        self.stack.last().copied()
    }
    fn conflicting(&self, i: Interval, b: usize) -> bool {
        !i.is_empty() && self.lowpt[i.high] > self.lowpt[b]
    }
    fn lowest(&self, p: ConflictPair) -> usize {
        if p.left.is_empty() {
            self.lowpt[p.right.low]
        } else if p.right.is_empty() {
            self.lowpt[p.left.low]
        } else {
            self.lowpt[p.left.low].min(self.lowpt[p.right.low])
        }
    }

    fn test(&mut self, v: usize) -> bool {
        let e = self.parent_edge[v];
        for idx in 0..self.out[v].len() {
            let ei = self.out[v][idx];
            let w = self.target[ei];
            self.stack_bottom[ei] = self.stack.len();
            if ei == self.parent_edge[w] {
                if !self.test(w) {
                    return false;
                }
            } else {
                self.lowpt_edge[ei] = ei;
                self.stack.push(ConflictPair {
                    left: Interval::EMPTY,
                    right: Interval { low: ei, high: ei },
                });
            }
            if self.lowpt[ei] < self.height[v] {
                if idx == 0 {
                    if e != NONE {
                        self.lowpt_edge[e] = self.lowpt_edge[ei];
                    }
                } else if !self.add_constraints(ei, e) {
                    return false;
                }
            }
        }
        if e != NONE {
            self.remove_back_edges(e);
        }
        true
    }

    fn add_constraints(&mut self, ei: usize, e: usize) -> bool {
        let mut p = ConflictPair::EMPTY;
        // Merge the return edges of ei into p.right.
        loop {
            let mut q = self.stack.pop().expect("return edge on stack");
            if !q.left.is_empty() {
                q.swap();
            }
            if !q.left.is_empty() {
                return false;
            }
            if self.lowpt[q.right.low] > self.lowpt[e] {
                if p.right.is_empty() {
                    p.right = q.right;
                } else {
                    self.reference[p.right.low] = q.right.high;
                }
                p.right.low = q.right.low;
            } else {
                self.reference[q.right.low] = self.lowpt_edge[e];
            }
            if self.stack.len() == self.stack_bottom[ei] {
                break;
            }
        }
        // Merge conflicting return edges of earlier siblings into p.left.
        while let Some(top) = self.top() {
            if !(self.conflicting(top.left, ei) || self.conflicting(top.right, ei)) {
                break;
            }
            let mut q = self.stack.pop().expect("nonempty");
            if self.conflicting(q.right, ei) {
                q.swap();
            }
            if self.conflicting(q.right, ei) {
                return false;
            }
            if p.right.low != NONE {
                self.reference[p.right.low] = q.right.high;
            }
            if q.right.low != NONE {
                p.right.low = q.right.low;
            }
            if p.left.is_empty() {
                p.left = q.left;
            } else {
                self.reference[p.left.low] = q.left.high;
            }
            p.left.low = q.left.low;
        }
        if !(p.left.is_empty() && p.right.is_empty()) {
            self.stack.push(p);
        }
        true
    }

    fn remove_back_edges(&mut self, e: usize) {
        let u = self.source[e];
        // Drop back edges ending at the parent u.
        while let Some(top) = self.top() {
            if self.lowest(top) != self.height[u] {
                break;
            }
            self.stack.pop();
        }
        if let Some(mut p) = self.stack.pop() {
            while p.left.high != NONE && self.target[p.left.high] == u {
                p.left.high = self.reference[p.left.high];
            }
            if p.left.high == NONE && p.left.low != NONE {
                self.reference[p.left.low] = p.right.low;
                p.left.low = NONE;
            }
            while p.right.high != NONE && self.target[p.right.high] == u {
                p.right.high = self.reference[p.right.high];
            }
            if p.right.high == NONE && p.right.low != NONE {
                self.reference[p.right.low] = p.left.low;
                p.right.low = NONE;
            }
            self.stack.push(p);
        }
        // The side of e is that of a highest return edge.
        if self.lowpt[e] < self.height[u]
            && let Some(top) = self.top()
        {
            let (hl, hr) = (top.left.high, top.right.high);
            self.reference[e] = if hl != NONE && (hr == NONE || self.lowpt[hl] > self.lowpt[hr]) {
                hl
            } else {
                hr
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use canonaut::enumerate::{EnumerateOptions, GraphEnumerator};
    use std::ops::ControlFlow;

    fn graph(n: usize, edges: &[(usize, usize)]) -> Vec<Set> {
        let mut g = vec![0; n];
        for &(a, b) in edges {
            g[a] |= bit(b);
            g[b] |= bit(a);
        }
        g
    }

    #[test]
    fn kuratowski_graphs_and_planar_families() {
        let k5: Vec<_> = (0..5)
            .flat_map(|a| (a + 1..5).map(move |b| (a, b)))
            .collect();
        assert!(!is_planar(&graph(5, &k5)));
        let k33: Vec<_> = (0..3).flat_map(|a| (3..6).map(move |b| (a, b))).collect();
        assert!(!is_planar(&graph(6, &k33)));
        // K5 minus an edge, K3,3 minus an edge, and the octahedron are planar.
        assert!(is_planar(&graph(5, &k5[1..])));
        assert!(is_planar(&graph(6, &k33[1..])));
        let octahedron: Vec<_> = (0..6)
            .flat_map(|a| (a + 1..6).map(move |b| (a, b)))
            .filter(|&(a, b)| b != a + 3)
            .collect();
        assert!(is_planar(&graph(6, &octahedron)));
        // Petersen graph: nonplanar; subdivided K3,3: nonplanar.
        let petersen = [
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 4),
            (4, 0),
            (0, 5),
            (1, 6),
            (2, 7),
            (3, 8),
            (4, 9),
            (5, 7),
            (7, 9),
            (9, 6),
            (6, 8),
            (8, 5),
        ];
        assert!(!is_planar(&graph(10, &petersen)));
        let mut sub = k33.clone();
        sub.retain(|&e| e != (0, 3));
        sub.extend([(0, 6), (6, 3)]);
        assert!(!is_planar(&graph(7, &sub)));
    }

    /// Connected planar graphs: OEIS A003094.
    #[test]
    fn connected_planar_counts() {
        for (n, expected) in [
            (1, 1u64),
            (2, 1),
            (3, 2),
            (4, 6),
            (5, 20),
            (6, 99),
            (7, 646),
            (8, 5974),
        ] {
            let mut options = EnumerateOptions::new(n);
            options.connected = true;
            let mut count = 0;
            let mut buf = [0; 64];
            GraphEnumerator::new(options)
                .unwrap()
                .generate(|g| {
                    if is_planar(super::super::bits::rows_of(g.adjacency(), &mut buf)) {
                        count += 1;
                    }
                    ControlFlow::Continue(())
                })
                .unwrap();
            assert_eq!(count, expected, "order {n}");
        }
    }

    /// Graph-by-graph agreement with nauty's planarg, which uses the same
    /// planarity.c as surge. PLANARITY_REFERENCE names a directory holding
    /// `<name>.g6` (connected graphs) and `<name>.planar.g6` (planarg's
    /// planar subset) for each name listed in it; skipped when unset.
    #[test]
    fn matches_planarg() {
        let Some(dir) = std::env::var_os("PLANARITY_REFERENCE") else {
            return;
        };
        let dir = std::path::PathBuf::from(dir);
        for name in ["c9", "c10", "rand"] {
            let read = |f: &str| std::fs::read(dir.join(f)).unwrap();
            let all = read(&format!("{name}.g6"));
            let planar: std::collections::HashSet<&[u8]> = read(&format!("{name}.planar.g6"))
                .leak()
                .split(|&c| c == b'\n')
                .filter(|l| !l.is_empty())
                .collect();
            let mut buf = [0; 64];
            let mut checked = 0;
            for line in all.split(|&c| c == b'\n').filter(|l| !l.is_empty()) {
                let mut record = line.to_vec();
                record.push(b'\n');
                let g = canonaut::graph6::parse_graph6(&record).unwrap();
                let rows = super::super::bits::rows_of(&g.adjacency, &mut buf);
                assert_eq!(
                    is_planar(rows),
                    planar.contains(line),
                    "{}",
                    String::from_utf8_lossy(line)
                );
                checked += 1;
            }
            eprintln!("{name}: {checked} graphs agree");
        }
    }
}
