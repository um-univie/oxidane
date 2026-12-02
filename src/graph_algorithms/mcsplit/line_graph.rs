use super::budget::{Budget, SearchTimeout};
use super::graph::{Graph, StereoLabel, stereo_label_key};
use super::search::{Pins, UNMAPPED};
use crate::molecule::bond::BondOrder;
use rustc_hash::FxHashMap;

/// A bond's node label for line-graph matching: its bond order plus the
/// (canonically ordered, so orientation-agnostic) pair of
/// [`StereoLabel`]s at its two endpoints. Bond order alone isn't enough —
/// two `Single` bonds are only actually interchangeable if their endpoint
/// atoms match too (a C-C bond is not the same thing as a C-O bond just
/// because both are single bonds, and a bond to an *R* centre is not the
/// same as a bond to an *S* one); this is the line-graph-vertex equivalent
/// of the endpoint atom-label check the clique-based
/// [`super::super::mces`] reduction does when building modular-product
/// *vertices*.
///
/// The `bool` marks a ring bond when ring-only matching is asked for, so a
/// ring bond never pairs with a chain bond.
type BondSignature = (BondOrder, bool, StereoLabel, StereoLabel);

/// The line graph of a [`Graph`]: one vertex per bond (labelled with its
/// [`BondSignature`]), with two vertices connected whenever the
/// corresponding bonds share an atom (labelled with that shared atom's
/// [`StereoLabel`]).
///
/// Searching for a maximum common *induced* subgraph of two line graphs
/// (via [`super::search`]) is exactly searching for a maximum common *edge*
/// subgraph of the original molecules: a line-graph vertex is a bond, so
/// maximizing matched vertices there directly maximizes matched bonds. Two
/// bond-pairs that share no atom in *either* molecule are simply
/// non-adjacent on both sides, which already satisfies the induced
/// constraint trivially — so independently-matching fragments combine for
/// free, with no separate mechanism needed for it (contrast with `mces`'s
/// "type-0" edges, which exist to give the modular-product/clique reduction
/// that same freedom by construction).
pub(super) struct LineGraph {
    pub bond_signature: Vec<BondSignature>,
    /// line-graph vertex -> the two (compact) atom indices of that bond.
    pub endpoints: Vec<(usize, usize)>,
    /// `adjacent_atom[i * n + j]`: the atom bonds `i` and `j` share, dense
    /// because the searches look it up on every refinement.
    adjacent_atom: Vec<Option<StereoLabel>>,
    /// How many other bonds each bond shares an atom with. Precomputed
    /// because the search consults it on every branch.
    degree: Vec<usize>,
    /// Bonds to interchangeable terminal atoms on the same atom (see
    /// [`McsplitGraph::twin`]).
    twin: Vec<Option<usize>>,
    /// The bonds sharing an atom with each bond.
    neighbours: Vec<Vec<usize>>,
}

impl LineGraph {
    pub fn from_graph(g: &Graph, budget: &Budget) -> Result<Self, SearchTimeout> {
        let mut bond_signature = Vec::new();
        let mut endpoints = Vec::new();
        for ((a, b), order) in g.bonds() {
            budget.check()?;
            let (label_a, label_b) = (g.labels[a], g.labels[b]);
            let (lo, hi) = if stereo_label_key(&label_a) <= stereo_label_key(&label_b) {
                (label_a, label_b)
            } else {
                (label_b, label_a)
            };
            bond_signature.push((order, g.ring_bonds.contains(&(a.min(b), a.max(b))), lo, hi));
            endpoints.push((a, b));
        }

        let n = endpoints.len();
        let mut adjacent_atom = vec![None; n * n];
        let mut degree = vec![0usize; n];
        let mut neighbours: Vec<Vec<usize>> = vec![Vec::new(); n];
        for i in 0..n {
            for j in (i + 1)..n {
                budget.check()?;
                let (a1, a2) = endpoints[i];
                let (b1, b2) = endpoints[j];
                let shared = if a1 == b1 || a1 == b2 {
                    Some(a1)
                } else if a2 == b1 || a2 == b2 {
                    Some(a2)
                } else {
                    None
                };
                if let Some(atom) = shared {
                    let label = g.labels[atom];
                    adjacent_atom[i * n + j] = Some(label);
                    adjacent_atom[j * n + i] = Some(label);
                    neighbours[i].push(j);
                    neighbours[j].push(i);
                    degree[i] += 1;
                    degree[j] += 1;
                }
            }
        }

        // A bond to a terminal atom is a twin of every other bond from the
        // same atom, with the same order, to a terminal atom of the same kind.
        let atom_degree: Vec<usize> = (0..g.labels.len()).map(|a| g.adjacency[a].len()).collect();
        let mut classes: FxHashMap<(usize, StereoLabel, BondOrder), usize> = FxHashMap::default();
        let mut twin = vec![None; n];
        for (i, &(a, b)) in endpoints.iter().enumerate() {
            let (hub, end) = match (atom_degree[a], atom_degree[b]) {
                (1, 1) => continue,
                (_, 1) => (a, b),
                (1, _) => (b, a),
                _ => continue,
            };
            let key = (hub, g.labels[end], bond_signature[i].0);
            let next = classes.len();
            twin[i] = Some(*classes.entry(key).or_insert(next));
        }
        let mut members = vec![0usize; classes.len()];
        for class in twin.iter().flatten() {
            members[*class] += 1;
        }
        for class in &mut twin {
            if class.is_some_and(|c| members[c] < 2) {
                *class = None;
            }
        }

        Ok(Self {
            bond_signature,
            endpoints,
            adjacent_atom,
            degree,
            twin,
            neighbours,
        })
    }

    pub fn shared_atom_label(&self, i: usize, j: usize) -> Option<StereoLabel> {
        self.adjacent_atom[i * self.endpoints.len() + j]
    }
}

impl super::search::McsplitGraph for LineGraph {
    type NodeLabel = BondSignature;
    type EdgeLabel = StereoLabel;
    const PINNED: bool = true;

    fn len(&self) -> usize {
        self.bond_signature.len()
    }

    fn node_label(&self, index: usize) -> BondSignature {
        self.bond_signature[index]
    }

    fn edge_label(&self, a: usize, b: usize) -> Option<StereoLabel> {
        self.shared_atom_label(a, b)
    }

    fn degree(&self, index: usize) -> usize {
        self.degree[index]
    }

    fn twin(&self, index: usize) -> Option<usize> {
        self.twin[index]
    }

    fn for_each_neighbour(&self, index: usize, f: &mut dyn FnMut(usize)) {
        for &other in &self.neighbours[index] {
            f(other);
        }
    }

    /// Matching bonds keeps which pairs of bonds share an atom, but not
    /// always which atom: three bonds that pairwise share an atom form a
    /// ring of three in one molecule and three bonds on one atom in the
    /// other, and larger pieces built on them (a bicyclobutane, a
    /// methylcyclopropane) can likewise pair bonds no atom mapping pairs.
    /// The bonds stand for a common substructure only if one atom mapping
    /// sends each bond onto its partner. Every matched bond next to `v`
    /// fixes where their shared atom and both bonds' other ends go; the
    /// match stays real while these never disagree. An atom left unpinned
    /// lies on one matched bond only, as does its image, so either way
    /// round extends to an atom mapping.
    fn pin(&self, other: &Self, v: usize, w: usize, partner: &[usize], pins: &mut Pins) -> bool {
        let far = |(p, q): (usize, usize), s: usize| if p == s { q } else { p };
        for &u in &self.neighbours[v] {
            let x = partner[u];
            if x == UNMAPPED {
                continue;
            }
            let (Some(a), Some(b)) = (
                shared(self.endpoints[v], self.endpoints[u]),
                shared(other.endpoints[w], other.endpoints[x]),
            ) else {
                return false;
            };
            if !(pins.pin(a, b)
                && pins.pin(far(self.endpoints[v], a), far(other.endpoints[w], b))
                && pins.pin(far(self.endpoints[u], a), far(other.endpoints[x], b)))
            {
                return false;
            }
        }
        true
    }
}

/// The atom two bonds share, if any.
fn shared((a1, a2): (usize, usize), (b1, b2): (usize, usize)) -> Option<usize> {
    if a1 == b1 || a1 == b2 {
        Some(a1)
    } else if a2 == b1 || a2 == b2 {
        Some(a2)
    } else {
        None
    }
}
