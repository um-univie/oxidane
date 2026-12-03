//! A connected core of several molecules, grown bond by bond.
//!
//! [`super::multi`] maps one molecule onto all the others together, choosing
//! a partner in every molecule for every bond it maps, so its search tree is
//! the product of those choices. When a group is diverse that product is
//! what costs: proving that seventeen fatty-acid esters share no five-bond
//! core means trying every way each chain carbon of every ester could stand
//! in for every other, although which partner molecule 3 offers has nothing
//! to do with which one molecule 2 offers.
//!
//! This search grows connected bond sets of one molecule instead (the
//! smallest, which has the fewest to grow), each set exactly once, and keeps,
//! for every other molecule separately, the list of ways the set embeds in
//! it. A set that some molecule cannot hold is dropped with everything that
//! contains it. The molecules then cost the sum of their embeddings, not the
//! product, which is what RDKit's FMCS exploits too. It is used for
//! connected cores only; a disconnected one is not grown from one piece.
//!
//! Sets are enumerated by the usual include-or-exclude rule: from a set `P`
//! and an excluded set `X`, each bond next to `P` and not in `X` is first
//! added (recursing) and then excluded for the bonds after it, so every
//! connected set containing the first bond chosen comes up once. The bound is
//! the size of `P` plus every bond still reachable from it without crossing
//! `X`. Sets with equally many bonds rank by their atoms: a set grows by at
//! most one atom per bond, and only by atoms those reachable bonds touch.

use super::budget::{Budget, SearchTimeout};
use super::graph::Graph;
use super::search::McsplitGraph;
use crate::molecule::bond::BondOrder;
use rustc_hash::{FxHashMap, FxHashSet};

/// What a core is worth: its bonds, then the atoms they cover, compared in
/// that order.
pub(super) type Score = (usize, usize);

/// One molecule as the search reads it.
struct Molecule<'g> {
    graph: &'g Graph,
    /// `neighbours[a]`: `(b, order, ring bond)` for each bond of atom `a`.
    neighbours: Vec<Vec<(usize, BondOrder, bool)>>,
    /// `bond[a * n + b]`: the bond between `a` and `b`, as for `neighbours`.
    bond: Vec<Option<(BondOrder, bool)>>,
    /// Rings as bonds (compact atom pairs, `a < b`).
    rings: Vec<Vec<(usize, usize)>>,
    /// `ring_of[pair]`: the rings through that bond.
    ring_of: FxHashMap<(usize, usize), Vec<usize>>,
    /// Terminal atoms that a symmetry swaps (same atom, same kind, same
    /// bond): embedding into one or another gives the same search.
    twin: Vec<Option<usize>>,
}

impl<'g> Molecule<'g> {
    fn new(graph: &'g Graph, ring_edges: &[Vec<(usize, usize)>], ring_only: bool) -> Self {
        let n = graph.len();
        let compact: FxHashMap<usize, usize> = graph
            .original_index
            .iter()
            .enumerate()
            .map(|(c, &o)| (o, c))
            .collect();
        let rings: Vec<Vec<(usize, usize)>> = ring_edges
            .iter()
            .filter_map(|edges| {
                edges
                    .iter()
                    .map(|&(a, b)| {
                        let (a, b) = (*compact.get(&a)?, *compact.get(&b)?);
                        graph.bond_order(a, b).map(|_| (a.min(b), a.max(b)))
                    })
                    .collect::<Option<Vec<_>>>()
            })
            .collect();
        let mut ring_of: FxHashMap<(usize, usize), Vec<usize>> = FxHashMap::default();
        for (r, ring) in rings.iter().enumerate() {
            for &pair in ring {
                ring_of.entry(pair).or_default().push(r);
            }
        }
        // A bond of a ring that is not whole in this graph still counts as a
        // ring bond, as the pruning counts it (by the source molecule's rings).
        for edges in ring_edges {
            for &(a, b) in edges {
                if let (Some(&a), Some(&b)) = (compact.get(&a), compact.get(&b)) {
                    ring_of.entry((a.min(b), a.max(b))).or_default();
                }
            }
        }
        let mut neighbours = vec![Vec::new(); n];
        let mut bond = vec![None; n * n];
        for ((a, b), order) in graph.bonds() {
            let ring = ring_only && graph.ring_bonds.contains(&(a.min(b), a.max(b)));
            neighbours[a].push((b, order, ring));
            neighbours[b].push((a, order, ring));
            bond[a * n + b] = Some((order, ring));
            bond[b * n + a] = Some((order, ring));
        }
        for list in &mut neighbours {
            list.sort_unstable_by_key(|&(b, _, _)| b);
        }
        let mut classes: FxHashMap<(usize, usize, BondOrder), usize> = FxHashMap::default();
        let mut label_ids: Vec<super::graph::StereoLabel> = Vec::new();
        let mut twin = vec![None; n];
        for end in 0..n {
            if let [(hub, order, _)] = neighbours[end][..] {
                if neighbours[hub].len() == 1 {
                    continue;
                }
                let label = graph.labels[end];
                let id = label_ids
                    .iter()
                    .position(|&l| l == label)
                    .unwrap_or_else(|| {
                        label_ids.push(label);
                        label_ids.len() - 1
                    });
                let next = classes.len();
                twin[end] = Some(*classes.entry((hub, id, order)).or_insert(next));
            }
        }
        Self {
            graph,
            neighbours,
            bond,
            rings,
            ring_of,
            twin,
        }
    }

    fn bond(&self, a: usize, b: usize) -> Option<(BondOrder, bool)> {
        self.bond[a * self.graph.len() + b]
    }

    /// Every ring bond among `bonds` lies on a ring wholly inside `bonds`.
    fn rings_whole(&self, bonds: &FxHashSet<(usize, usize)>) -> bool {
        bonds.iter().all(|pair| match self.ring_of.get(pair) {
            None => true,
            Some(rings) => rings
                .iter()
                .any(|&r| self.rings[r].iter().all(|edge| bonds.contains(edge))),
        })
    }
}

/// An embedding of the grown set into one molecule: `image[a]` for each atom
/// `a` of the first molecule, `usize::MAX` where `a` is not in the set.
type Embedding = Vec<usize>;

const UNMAPPED: usize = usize::MAX;

struct Search<'a, 'g> {
    molecules: &'a [Molecule<'g>],
    /// The first molecule's bonds, compact pairs, and the bonds touching
    /// each of its atoms.
    edges: Vec<(usize, usize)>,
    edges_at: Vec<Vec<usize>>,
    complete_rings: bool,
    budget: &'a Budget,
    /// For the first molecule: whether each bond is a ring bond, the rings
    /// through it, and the bonds of each ring (as bond indices).
    ring_bond: Vec<bool>,
    edge_rings: Vec<Vec<usize>>,
    ring_edges: Vec<Vec<usize>>,
    /// Bonds and atoms of the best set.
    best: Score,
    /// The best set and, per other molecule, an embedding of it.
    best_set: Vec<usize>,
    best_images: Vec<Embedding>,
    ceiling: Score,
    /// How many bonds of the set touch each atom of the first molecule, and
    /// how many atoms they cover.
    cover: Vec<u32>,
    atoms: usize,
}

/// The largest connected bond set of `graphs[0]` that every other graph
/// holds (most bonds, then most atoms), bigger than `floor`, as one tuple
/// of bonds per set bond (`tuple[g]` the bond of `graphs[g]`, compact
/// pairs); empty if nothing beats `floor`. `ceiling` must bound every core
/// the graphs share: the search stops on reaching it, and never looks for
/// more bonds than it allows. The flag says whether `budget` ran out first.
pub(super) fn grow_core(
    graphs: &[&Graph],
    rings: &[&[Vec<(usize, usize)>]],
    ring_only: bool,
    complete_rings: bool,
    budget: &Budget,
    floor: Score,
    ceiling: Score,
) -> (Vec<Vec<(usize, usize)>>, bool) {
    let molecules: Vec<Molecule<'_>> = graphs
        .iter()
        .zip(rings)
        .map(|(g, r)| Molecule::new(g, r, ring_only))
        .collect();
    let first = &molecules[0];
    let mut edges: Vec<(usize, usize)> = first.graph.bonds().map(|(pair, _)| pair).collect();
    edges.sort_unstable();
    let mut edges_at = vec![Vec::new(); first.graph.len()];
    for (i, &(a, b)) in edges.iter().enumerate() {
        edges_at[a].push(i);
        edges_at[b].push(i);
    }
    let index: FxHashMap<(usize, usize), usize> = edges
        .iter()
        .enumerate()
        .map(|(i, &pair)| (pair, i))
        .collect();
    let ring_bond: Vec<bool> = edges
        .iter()
        .map(|pair| first.ring_of.contains_key(pair))
        .collect();
    let edge_rings: Vec<Vec<usize>> = edges
        .iter()
        .map(|pair| first.ring_of.get(pair).cloned().unwrap_or_default())
        .collect();
    let ring_edges: Vec<Vec<usize>> = first
        .rings
        .iter()
        .map(|ring| ring.iter().map(|pair| index[pair]).collect())
        .collect();
    let mut search = Search {
        molecules: &molecules,
        edges,
        edges_at,
        complete_rings,
        budget,
        ring_bond,
        edge_rings,
        ring_edges,
        best: floor,
        best_set: Vec::new(),
        best_images: Vec::new(),
        ceiling,
        cover: vec![0; first.graph.len()],
        atoms: 0,
    };
    let completed = search.run().is_ok();
    let tuples = search
        .best_set
        .iter()
        .map(|&e| {
            let (a, b) = search.edges[e];
            let mut tuple = vec![(a, b)];
            for image in &search.best_images {
                let (x, y) = (image[a], image[b]);
                tuple.push((x.min(y), x.max(y)));
            }
            tuple
        })
        .collect();
    (tuples, !completed)
}

impl Search<'_, '_> {
    fn run(&mut self) -> Result<(), SearchTimeout> {
        let n_edges = self.edges.len();
        // A bond whose kind some molecule lacks altogether can never join.
        let mut excluded: Vec<bool> = (0..n_edges)
            .map(|e| self.seed_embeddings(e).is_none())
            .collect();
        let mut in_set = vec![false; n_edges];
        for root in 0..n_edges {
            if self.best >= self.ceiling {
                break;
            }
            if excluded[root] {
                continue;
            }
            let Some(embeddings) = self.seed_embeddings(root) else {
                excluded[root] = true;
                continue;
            };
            in_set[root] = true;
            self.cover(root, true);
            let mut set = vec![root];
            let mut excluded_here = excluded.clone();
            let result = self.grow(&mut set, &mut in_set, &mut excluded_here, &embeddings);
            self.cover(root, false);
            in_set[root] = false;
            result?;
            // Sets with this root are done; later roots must not use it.
            excluded[root] = true;
        }
        Ok(())
    }

    /// Embeddings of the single bond `e` into every other molecule, or
    /// `None` if some molecule has no bond like it.
    fn seed_embeddings(&self, e: usize) -> Option<Vec<Vec<Embedding>>> {
        let (a, b) = self.edges[e];
        let first = &self.molecules[0];
        let (order, ring) = first.bond(a, b).expect("an edge of the first molecule");
        let n0 = first.graph.len();
        let mut all = Vec::with_capacity(self.molecules.len() - 1);
        for other in &self.molecules[1..] {
            let mut found = Vec::new();
            for x in 0..other.graph.len() {
                if other.graph.labels[x] != first.graph.labels[a] {
                    continue;
                }
                for &(y, o, r) in &other.neighbours[x] {
                    if o == order && r == ring && other.graph.labels[y] == first.graph.labels[b] {
                        let mut image = vec![UNMAPPED; n0];
                        image[a] = x;
                        image[b] = y;
                        found.push(image);
                    }
                }
            }
            if found.is_empty() {
                return None;
            }
            all.push(found);
        }
        Some(all)
    }

    /// The embeddings of the set plus bond `e`, given those of the set; `None`
    /// if some molecule has none.
    fn extend(&self, e: usize, embeddings: &[Vec<Embedding>]) -> Option<Vec<Vec<Embedding>>> {
        let (a, b) = self.edges[e];
        let first = &self.molecules[0];
        let (order, ring) = first.bond(a, b).expect("an edge of the first molecule");
        let mut all = Vec::with_capacity(embeddings.len());
        for (other, list) in self.molecules[1..].iter().zip(embeddings) {
            let mut next = Vec::new();
            for image in list {
                match (image[a] != UNMAPPED, image[b] != UNMAPPED) {
                    (true, true) => {
                        if other.bond(image[a], image[b]) == Some((order, ring)) {
                            next.push(image.clone());
                        }
                    }
                    (true, false) | (false, true) => {
                        let (known, new) = if image[a] != UNMAPPED { (a, b) } else { (b, a) };
                        let from = image[known];
                        let mut tried_twins: Vec<usize> = Vec::new();
                        for &(y, o, r) in &other.neighbours[from] {
                            if o != order
                                || r != ring
                                || other.graph.labels[y] != first.graph.labels[new]
                                || image.contains(&y)
                            {
                                continue;
                            }
                            if let Some(class) = other.twin[y] {
                                if tried_twins.contains(&class) {
                                    continue;
                                }
                                tried_twins.push(class);
                            }
                            let mut grown = image.clone();
                            grown[new] = y;
                            next.push(grown);
                        }
                    }
                    (false, false) => unreachable!("grown sets stay connected"),
                }
            }
            if next.is_empty() {
                return None;
            }
            all.push(next);
        }
        Some(all)
    }

    fn grow(
        &mut self,
        set: &mut Vec<usize>,
        in_set: &mut Vec<bool>,
        excluded: &mut Vec<bool>,
        embeddings: &[Vec<Embedding>],
    ) -> Result<(), SearchTimeout> {
        self.budget.check()?;
        // A ring bond whose every ring has an excluded bond can never be in
        // the core: a set holding one is a dead end, and the bound and the
        // frontier leave such bonds out.
        let blocked = self.blocked(excluded);
        if set.iter().any(|&e| blocked[e]) {
            return Ok(());
        }
        if (set.len(), self.atoms) > self.best {
            self.offer(set, embeddings);
        }
        if self.best >= self.ceiling {
            return Ok(());
        }
        // Bound: the set plus every bond reachable from it around `blocked`,
        // no more than `ceiling` allows, and for atoms, one per bond still
        // to come while new ones remain.
        let (more, new_atoms) = self.reachable(set, in_set, &blocked);
        let bonds = (set.len() + more).min(self.ceiling.0);
        let atoms = self.atoms + (bonds.saturating_sub(set.len())).min(new_atoms);
        if (bonds, atoms) <= self.best {
            return Ok(());
        }
        let mut frontier: Vec<usize> = Vec::new();
        for &e in set.iter() {
            let (a, b) = self.edges[e];
            for &f in self.edges_at[a].iter().chain(&self.edges_at[b]) {
                if !in_set[f] && !blocked[f] && !frontier.contains(&f) {
                    frontier.push(f);
                }
            }
        }
        frontier.sort_unstable();
        let mut newly_excluded = Vec::new();
        for f in frontier {
            if excluded[f] {
                continue;
            }
            if let Some(grown) = self.extend(f, embeddings) {
                set.push(f);
                in_set[f] = true;
                self.cover(f, true);
                let result = self.grow(set, in_set, excluded, &grown);
                self.cover(f, false);
                in_set[f] = false;
                set.pop();
                if let Err(e) = result {
                    for g in newly_excluded {
                        excluded[g] = false;
                    }
                    return Err(e);
                }
                if self.best >= self.ceiling {
                    break;
                }
            }
            excluded[f] = true;
            newly_excluded.push(f);
        }
        for g in newly_excluded {
            excluded[g] = false;
        }
        Ok(())
    }

    /// `excluded`, plus, under ring completeness, every ring bond whose rings
    /// all hold an excluded (or so blocked) bond.
    fn blocked(&self, excluded: &[bool]) -> Vec<bool> {
        let mut blocked = excluded.to_vec();
        if !self.complete_rings {
            return blocked;
        }
        let mut dead = vec![false; self.ring_edges.len()];
        loop {
            for (r, edges) in self.ring_edges.iter().enumerate() {
                if !dead[r] && edges.iter().any(|&e| blocked[e]) {
                    dead[r] = true;
                }
            }
            let mut changed = false;
            for (e, blocked) in blocked.iter_mut().enumerate() {
                if !*blocked && self.ring_bond[e] && self.edge_rings[e].iter().all(|&r| dead[r]) {
                    *blocked = true;
                    changed = true;
                }
            }
            if !changed {
                return blocked;
            }
        }
    }

    /// Counts bond `e` into the set's atoms, or out of them.
    fn cover(&mut self, e: usize, add: bool) {
        let (a, b) = self.edges[e];
        for atom in [a, b] {
            if add {
                self.cover[atom] += 1;
                self.atoms += usize::from(self.cover[atom] == 1);
            } else {
                self.cover[atom] -= 1;
                self.atoms -= usize::from(self.cover[atom] == 0);
            }
        }
    }

    /// Bonds outside the set reachable from it without crossing `excluded`,
    /// and the atoms they touch that the set does not cover.
    fn reachable(&self, set: &[usize], in_set: &[bool], excluded: &[bool]) -> (usize, usize) {
        let mut seen = vec![false; self.edges.len()];
        let mut seen_atom = vec![false; self.cover.len()];
        let mut stack: Vec<usize> = set.to_vec();
        for &e in set {
            seen[e] = true;
        }
        let (mut count, mut atoms) = (0, 0);
        while let Some(e) = stack.pop() {
            let (a, b) = self.edges[e];
            for &f in self.edges_at[a].iter().chain(&self.edges_at[b]) {
                if !seen[f] && !excluded[f] && !in_set[f] {
                    seen[f] = true;
                    count += 1;
                    stack.push(f);
                    let (x, y) = self.edges[f];
                    for atom in [x, y] {
                        if self.cover[atom] == 0 && !seen_atom[atom] {
                            seen_atom[atom] = true;
                            atoms += 1;
                        }
                    }
                }
            }
        }
        (count, atoms)
    }

    /// Records the set as the best if it satisfies ring completeness in every
    /// molecule (in some embedding, for the others).
    fn offer(&mut self, set: &[usize], embeddings: &[Vec<Embedding>]) {
        let first = &self.molecules[0];
        let own: FxHashSet<(usize, usize)> = set.iter().map(|&e| self.edges[e]).collect();
        if self.complete_rings && !first.rings_whole(&own) {
            return;
        }
        let mut chosen = Vec::with_capacity(embeddings.len());
        for (other, list) in self.molecules[1..].iter().zip(embeddings) {
            let fits = list.iter().find(|image| {
                !self.complete_rings || {
                    let mapped: FxHashSet<(usize, usize)> = own
                        .iter()
                        .map(|&(a, b)| {
                            let (x, y) = (image[a], image[b]);
                            (x.min(y), x.max(y))
                        })
                        .collect();
                    other.rings_whole(&mapped)
                }
            });
            match fits {
                Some(image) => chosen.push(image.clone()),
                None => return,
            }
        }
        self.best = (set.len(), self.atoms);
        self.best_set = set.to_vec();
        self.best_images = chosen;
    }
}
