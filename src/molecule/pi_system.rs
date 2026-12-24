//! Which cycles of a molecule could carry a π system at all.
//!
//! Aromaticity perception has to decide, for a ring atom, whether a double bond
//! it carries points out of the ring and so has already spent the p-orbital the
//! ring wanted. The rule that decides this asks whether the bond lies in a ring,
//! and reads that off the molecule's whole cyclic-bond set. That is wrong when
//! the bond's only cycle is one no π system can run through:
//!
//! > `C1CCCN=C2SC(=C)C(=O)N2CC1` and `CCCCN=C2SC(=C)C(=O)N2CC` are the same
//! > compound apart from a tether of four saturated carbons joining two ends
//! > remote from the thiazolone ring. The tether closes a macrocycle, so the
//! > imine `C=N` lies on a cycle and is not counted exocyclic, and that carbon
//! > donates an electron instead of none: six π electrons on the five-ring
//! > rather than five. In the open chain the same bond has no cycle, is
//! > counted exocyclic, and the ring is left alone. One writing is perceived
//! > aromatic and the other is not, decided by carbons that contribute
//! > nothing.
//!
//! Neither is aromatic. The ring is a 2-imino-thiazolidin-4-one carrying an
//! exocyclic methylene, and all three of its carbons have a double bond leaving
//! it. RDKit reaches the same answer as the unfixed rule here, and by the same
//! route -- its exocyclic test is `RingInfo::numBondRings`, which is likewise
//! blind to which ring.
//!
//! So the cycles are filtered before the rule sees them. An atom with no
//! p-orbital to offer is dropped, and what survives 2-coring the rest lies on a
//! cycle *of π-capable atoms*. The imine nitrogen loses its saturated
//! neighbour, falls to degree one and is peeled with it, so both writings agree
//! the `C=N` is exocyclic. Benzene, pyrrole, uracil and porphine are untouched,
//! their ring atoms being π-capable throughout.
//!
//! Nothing here reads a bond order, so it gives one answer for a compound
//! however that compound was written.

use crate::molecule::base::{MoleculeCore, effective_valency};
use crate::molecule::bond::BondOrder;
use crate::molecule::bond::BondSet;
use crate::molecule::chirality::ChiralClass;

/// How many π bonds an atom must form.
///
/// `valence - σ bonds`, where every bond counts once towards σ regardless of
/// the order it was drawn with, and hydrogens are counted because this crate
/// carries them as atoms.
///
/// `None` for an atom whose valence the model does not define -- the transition
/// metals, for which `VALENCIES` is `None`. A Hückel π count does not describe
/// metal-centre aromaticity in the first place, so rather than guess, such an
/// atom is treated as not π-capable and the π system is broken there.
pub fn pi_demand<M: MoleculeCore + ?Sized>(molecule: &M, atom: usize) -> Option<u8> {
    let atomic_number = *molecule.atomic_numbers().get(atom)?;
    let charge = molecule.charges().get(atom).copied().unwrap_or(0);
    let valence = effective_valency(atomic_number, charge)?;
    // A dative bond is the donor's lone pair, not one of its σ bonds: the
    // nitrogen of `[n]->[Ag+]` is still a pyridine's.
    let sigma = molecule
        .get_atom_bonds(atom)?
        .iter()
        .filter(|bond| bond.bond_order() != BondOrder::Coordinate)
        .count() as i8;

    // Unpaired electrons are *not* subtracted here. The recorded
    // radical count is itself derived from the input's bond orders -- an
    // aromatic bond counts 1.5 towards valence, so `[cH]` in a five-ring adds
    // to a full carbon valence and its unpaired electron disappears, while the
    // same atom written `[CH]` keeps it. Subtracting that would import the
    // dependence on the writing this module exists to avoid.
    Some((valence - sigma).max(0) as u8)
}

/// Every atom's π demand, indexed by atom.
pub fn pi_demands<M: MoleculeCore + ?Sized>(molecule: &M) -> Vec<u8> {
    (0..molecule.atomic_numbers().len())
        .map(|atom| pi_demand(molecule, atom).unwrap_or(0))
        .collect()
}

/// Whether an atom could take part in a ring's π system at all.
///
/// It can if it needs a π bond, or if it has a p orbital free to put into one:
/// a lone pair on a group 15 or 16 atom or a carbanion, or an empty orbital on
/// boron or a carbocation. What decides the second case is σ-connectivity, not
/// charge, and both of the ways to get that wrong are reachable:
///
/// * A quaternary `[N+]` has four σ bonds and no lone pair left, so it is as
///   saturated as a `CH2` is and breaks conjugation the same way. Taking any
///   formal charge as evidence of π activity would keep it and leave a
///   macrocycle looking conjugated through an sp3 centre.
/// * A pyrrole `[nH]`, a sulfonium `[s+]` and a thiophene `[s]` all have a lone
///   pair to donate and no π demand at all, so a rule that asked only for
///   demand would throw away most heteroaromatics.
///
/// A neutral saturated carbon is the case this excludes, and it is the case
/// that matters: it is what breaks a ring's conjugation.
pub fn is_pi_capable<M: MoleculeCore + ?Sized>(molecule: &M, atom: usize, demand: u8) -> bool {
    if demand > 0 {
        return true;
    }
    let Some(&atomic_number) = molecule.atomic_numbers().get(atom) else {
        return false;
    };
    let Some(bonds) = molecule.get_atom_bonds(atom) else {
        return false;
    };
    let sigma = bonds
        .iter()
        .filter(|bond| bond.bond_order() != BondOrder::Coordinate)
        .count();
    let charge = molecule.charges().get(atom).copied().unwrap_or(0);

    match atomic_number {
        // Boron: three bonds and an empty p orbital, as in borepine.
        5 => sigma <= 3,
        // Carbon only when the charge gives it a lone pair or an empty orbital,
        // which it has spent if it is already four-coordinate.
        6 => charge != 0 && sigma <= 3,
        // Groups 15 and 16 keep a lone pair while they have one to keep.
        7 | 15 | 33 | 51 | 8 | 16 | 34 | 52 => sigma <= 3,
        _ => false,
    }
}

/// The subset of `cyclic_bonds` lying on a cycle of π-capable atoms.
///
/// This is what perception's "is this double bond exocyclic" test should be
/// asking against, rather than the molecule's whole cyclic-bond set -- see the
/// module documentation for the pair of molecules that separates the two.
pub fn conjugated_ring_bonds<M: MoleculeCore + ?Sized>(
    molecule: &M,
    cyclic_bonds: &BondSet,
) -> BondSet {
    let atom_count = molecule.atomic_numbers().len();
    let demands = pi_demands(molecule);
    let capable: Vec<bool> = (0..atom_count)
        .map(|atom| is_pi_capable(molecule, atom, demands[atom]))
        .collect();
    conjugated_ring_bonds_with(molecule, cyclic_bonds, &capable)
}

/// [`conjugated_ring_bonds`] against a π-capability already worked out.
///
/// Perception asks which atoms can put an orbital into a ring before it knows
/// what the rings are -- it is what tells it whether to look for any -- so the
/// answer is computed once and handed here rather than worked out twice.
pub fn conjugated_ring_bonds_with<M: MoleculeCore + ?Sized>(
    molecule: &M,
    cyclic_bonds: &BondSet,
    capable: &[bool],
) -> BondSet {
    let atom_count = molecule.atomic_numbers().len();

    // Degree within the cyclic-bond graph, counting only π-capable ends.
    let mut keep: Vec<bool> = (0..atom_count)
        .map(|atom| capable.get(atom).copied().unwrap_or(false))
        .collect();
    let mut degree = vec![0u32; atom_count];
    for &(a, b) in cyclic_bonds {
        if keep[a] && keep[b] {
            degree[a] += 1;
            degree[b] += 1;
        }
    }

    // 2-core: a vertex of degree one lies on no cycle, and peeling it can drop
    // its neighbour to degree one in turn.
    let mut peeled: Vec<usize> = (0..atom_count)
        .filter(|&a| keep[a] && degree[a] <= 1)
        .collect();
    while let Some(atom) = peeled.pop() {
        if !keep[atom] {
            continue;
        }
        keep[atom] = false;
        let Some(bonds) = molecule.get_atom_bonds(atom) else {
            continue;
        };
        for bond in bonds {
            let target = bond.target();
            if target >= atom_count || !keep[target] {
                continue;
            }
            if !cyclic_bonds.contains(&(atom.min(target), atom.max(target))) {
                continue;
            }
            degree[target] = degree[target].saturating_sub(1);
            if degree[target] <= 1 {
                peeled.push(target);
            }
        }
    }

    cyclic_bonds
        .iter()
        .copied()
        .filter(|&(a, b)| keep[a] && keep[b])
        .collect()
}

/// Whether the bond orders the molecule already carries satisfy every atom that
/// `aromatic` touches.
///
/// A cheap witness for [`kekulize`]: if no atom is short of π bonds, the double
/// bonds already there *are* a Kekulé structure for `aromatic`, and no matching
/// can do better than satisfy everyone. Perception asks this of a molecule that
/// has just been localized, where it holds for all but a handful in a hundred
/// thousand, and only when it fails is the matching worth running.
pub fn aromatic_set_is_satisfied<M: MoleculeCore + ?Sized>(
    molecule: &M,
    aromatic: &BondSet,
) -> bool {
    let atom_count = molecule.atomic_numbers().len();
    let mut seen = vec![false; atom_count];
    for &(first, second) in aromatic {
        for atom in [first, second] {
            if seen[atom] {
                continue;
            }
            seen[atom] = true;
            let Some(bonds) = molecule.get_atom_bonds(atom) else {
                continue;
            };
            let mut pi = 0i16;
            let mut inside = 0i16;
            for bond in bonds {
                let order = match bond.bond_order() {
                    BondOrder::Double => 1,
                    BondOrder::Triple => 2,
                    // An aromatic bond is not a π bond this can count, so a
                    // molecule still holding one is not a witness to anything.
                    BondOrder::Aromatic => return false,
                    _ => 0,
                };
                pi += order;
                let target = bond.target();
                if aromatic.contains(&(atom.min(target), atom.max(target))) {
                    inside += order;
                }
            }
            // A witness has to be a matching, because that is what writing the
            // ring back out will look for: every atom of the set takes one
            // double bond from inside it, or none and gives a lone pair
            // instead. An atom holding two is a cumulated centre, and the
            // matching has no such move. `N1=[P+]=NSN=[P+]=NS1` is the case the
            // corpus found: each phosphorus spends its whole π demand on the
            // two `N=P` bonds, so counting demand alone called the ring
            // satisfied, and it was written `s1n[p+]nsn[p+]n1` -- which this
            // crate's own reader then refused.
            if inside > 1 {
                return false;
            }
            if pi != pi_demand(molecule, atom).unwrap_or(0) as i16 {
                return false;
            }
        }
    }
    true
}

/// The result of asking whether a set of aromatic bonds can be written as
/// alternating single and double ones.
pub struct Kekulization {
    /// The partner each atom takes its double bond from, where it has one.
    pub matched: Vec<Option<usize>>,
    /// Which connected run of aromatic bonds each atom belongs to, or
    /// `usize::MAX` for an atom with no aromatic bond.
    pub component: Vec<usize>,
    /// Whether each component holds an atom the matching could not satisfy.
    pub deficient: Vec<bool>,
    /// Every such atom, in index order. Empty when the whole set works out.
    pub unsatisfied: Vec<usize>,
}

impl Kekulization {
    /// Whether the run of aromatic bonds this atom belongs to has no Kekulé
    /// structure. False for an atom with no aromatic bond.
    pub fn is_atom_deficient(&self, atom: usize) -> bool {
        self.component
            .get(atom)
            .is_some_and(|&label| label != usize::MAX && self.deficient[label])
    }
}

/// Works out which of `aromatic` would be the double bonds.
///
/// Each atom's π demand is what its element, charge and σ-connectivity require,
/// less the π bonds already committed on the bonds *outside* `aromatic`.
/// Satisfying as many of the remaining demands as possible over `aromatic` is a
/// maximum matching, and it has to be an exact one -- a greedy pairing leaves
/// atoms unpaired that could have been paired, and an unpaired demand is an
/// unpaired electron, so a greedy answer invents radicals.
///
/// A component holding an atom the matching leaves wanting has no Kekulé
/// structure at all: `O=c1ccccc1` is five carbons wanting a double bond each,
/// and one of them must go without. Which one is decided by the order the atoms
/// happen to be numbered in, so such a component must not be acted on.
pub fn kekulize<M: MoleculeCore + ?Sized>(molecule: &M, aromatic: &BondSet) -> Kekulization {
    let atom_count = molecule.atomic_numbers().len();
    if aromatic.is_empty() {
        return Kekulization {
            matched: Vec::new(),
            component: Vec::new(),
            deficient: Vec::new(),
            unsatisfied: Vec::new(),
        };
    }
    let mut in_aromatic = vec![false; atom_count];
    for &(first, second) in aromatic {
        in_aromatic[first] = true;
        in_aromatic[second] = true;
    }

    // Only the atoms an aromatic bond touches can be part of the answer, so the
    // demand of the rest is never worked out.
    let mut residual = vec![0i16; atom_count];
    for atom in 0..atom_count {
        if !in_aromatic[atom] {
            continue;
        }
        let Some(bonds) = molecule.get_atom_bonds(atom) else {
            continue;
        };
        let mut spent = 0i16;
        for bond in bonds {
            let target = bond.target();
            if aromatic.contains(&(atom.min(target), atom.max(target))) {
                continue;
            }
            match bond.bond_order() {
                BondOrder::Double => spent += 1,
                BondOrder::Triple => spent += 2,
                _ => (),
            }
        }
        residual[atom] = pi_demand(molecule, atom).unwrap_or(0) as i16 - spent;
    }

    let edges: Vec<(usize, usize)> = aromatic
        .iter()
        .copied()
        .filter(|&(first, second)| residual[first] >= 1 && residual[second] >= 1)
        .collect();
    let matched = crate::molecule::matching::maximum_matching(atom_count, &edges);

    // Nothing left wanting means no component can be deficient, and the walk
    // that works out which one an atom belongs to need not happen at all.
    let any_unsatisfied = (0..atom_count)
        .any(|atom| in_aromatic[atom] && residual[atom] >= 1 && matched[atom].is_none());
    if !any_unsatisfied {
        return Kekulization {
            matched,
            component: Vec::new(),
            deficient: Vec::new(),
            unsatisfied: Vec::new(),
        };
    }

    let mut component = vec![usize::MAX; atom_count];
    let mut deficient: Vec<bool> = Vec::new();
    let mut unsatisfied = Vec::new();
    let mut stack = Vec::new();
    for atom in 0..atom_count {
        if component[atom] != usize::MAX || !in_aromatic[atom] {
            continue;
        }
        let label = deficient.len();
        deficient.push(false);
        component[atom] = label;
        stack.push(atom);
        while let Some(current) = stack.pop() {
            if residual[current] >= 1 && matched[current].is_none() {
                deficient[label] = true;
                unsatisfied.push(current);
            }
            let Some(bonds) = molecule.get_atom_bonds(current) else {
                continue;
            };
            for bond in bonds {
                let target = bond.target();
                if !aromatic.contains(&(current.min(target), current.max(target))) {
                    continue;
                }
                if component[target] == usize::MAX {
                    component[target] = label;
                    stack.push(target);
                }
            }
        }
    }
    unsatisfied.sort_unstable();

    Kekulization {
        matched,
        component,
        deficient,
        unsatisfied,
    }
}

/// A bond whose order [`canonical_kekule_structure`] changed, with the order it
/// was written with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WrittenOrder {
    pub first: usize,
    pub second: usize,
    pub order: BondOrder,
}

/// Replaces the written placement of double bonds in every conjugated system
/// by one that depends only on the σ-graph, and returns the bonds it changed.
///
/// Aromaticity perception counts π electrons ring by ring, and an atom whose
/// double bond leaves the ring counts differently from one whose double bond
/// stays in it. Where a conjugated system has more than one Kekulé structure,
/// the written one therefore decides what is perceived, and two SMILES of one
/// molecule can be perceived differently. This function removes that freedom.
///
/// The bonds considered are the single and double bonds between atoms that each
/// need exactly one π bond ([`pi_demand`]) and have it from one of these bonds.
/// The written double bonds are a perfect matching of those atoms. Another
/// perfect matching is chosen lexicographically
/// ([`crate::molecule::matching::lexicographic_degree_constrained_subgraph`]):
/// bonds are offered a double bond in order of the shortest cycle through them,
/// six-membered rings first, then by how far the ring size is from six, and
/// bonds in no ring last, ties broken by the canonical
/// order of the molecule (canonaut, atoms coloured by element, charge, isotope,
/// membership in the matched set and the π bonds committed outside it). All of
/// this is the same for every SMILES of one molecule, so the matching is a
/// function of the molecule alone, up to its automorphisms. Offering small
/// rings first keeps a benzene ring's own Kekulé structure where a quinoid
/// alternative exists, so perception sees the sextet, in the spirit of Clar's
/// rule. A double bond with a stated geometry is a stereo fact and stays where
/// it was written.
///
/// A forest has at most one perfect matching, so a system without a cycle is
/// left as written and costs no canonical labeling.
///
/// The ring-first order is a heuristic for the chemically preferred Kekulé
/// structure. Its failure mode is a conjugated system whose aromatic reading
/// needs a double bond in a larger ring while a smaller ring could take it;
/// perception then sees fewer aromatic rings than the best structure gives.
///
/// Complexity: one canonical labeling of the molecule (exponential in the worst
/// case, near-linear for molecular graphs, see canonaut) and one maximum
/// matching, `O(V E)` with the blossom algorithm of Edmonds (1965).
pub fn canonical_kekule_structure<M: MoleculeCore + ?Sized>(molecule: &mut M) -> Vec<WrittenOrder> {
    let n = molecule.atomic_numbers().len();
    let demand = pi_demands(molecule);
    let mut considered: Vec<(usize, usize)> = Vec::new();
    let mut double_inside = vec![0u8; n];
    let mut committed_outside = vec![0u8; n];
    for atom in 0..n {
        let Some(bonds) = molecule.get_atom_bonds(atom) else {
            continue;
        };
        for bond in bonds {
            let target = bond.target();
            let order = bond.bond_order();
            let inside = demand[atom] == 1
                && demand.get(target) == Some(&1)
                && matches!(order, BondOrder::Single | BondOrder::Double);
            if inside {
                if order == BondOrder::Double {
                    double_inside[atom] += 1;
                }
                if atom < target {
                    considered.push((atom, target));
                }
            } else {
                committed_outside[atom] += match order {
                    BondOrder::Double => 1,
                    BondOrder::Triple => 2,
                    _ => 0,
                };
            }
        }
    }
    // Matched atoms: one double bond among the considered ones and nothing
    // committed elsewhere. An atom left without its π bond (a radical) or with
    // it outside keeps every bond as written.
    // A double bond with a stated geometry is a stereo fact, not a choice of
    // notation, so it stays where it was written: both of its atoms are left out
    // of the matching.
    let states_geometry = |atom: usize| {
        molecule.chiral_classes().is_some_and(|classes| {
            matches!(
                classes.get(atom),
                Some(ChiralClass::CisTransClockwise | ChiralClass::CisTransCounterclockwise)
            )
        })
    };
    let mut fixed = vec![false; n];
    for atom in 0..n {
        if !states_geometry(atom) {
            continue;
        }
        fixed[atom] = true;
        for bond in molecule.get_atom_bonds(atom).unwrap_or_default() {
            if bond.bond_order() == BondOrder::Double {
                fixed[bond.target()] = true;
            }
        }
    }
    let matched: Vec<bool> = (0..n)
        .map(|atom| {
            demand[atom] == 1
                && double_inside[atom] == 1
                && committed_outside[atom] == 0
                && !fixed[atom]
        })
        .collect();
    let edges: Vec<(usize, usize)> = considered
        .into_iter()
        .filter(|&(a, b)| matched[a] && matched[b])
        .collect();
    if !has_cycle(n, &edges) {
        return Vec::new();
    }

    let colors: Vec<(u8, i8, u16, bool, u8)> = (0..n)
        .map(|atom| {
            (
                molecule.atomic_numbers()[atom],
                molecule.charges().get(atom).copied().unwrap_or(0),
                molecule
                    .isotopes()
                    .and_then(|isotopes| isotopes.get(atom).copied())
                    .unwrap_or(0),
                matched[atom],
                committed_outside[atom] + u8::from(fixed[atom]),
            )
        })
        .collect();
    let neighbours: Vec<Vec<usize>> = (0..n)
        .map(|atom| {
            molecule
                .get_atom_bonds(atom)
                .unwrap_or_default()
                .iter()
                .map(|bond| bond.target())
                .filter(|&target| target != atom && target < n)
                .collect()
        })
        .collect();
    let rank = canonical_ranks(&colors, &neighbours);

    // Which perfect matching to take: double bonds go first into six-membered
    // rings, then into rings by how far their size is from six, and last onto
    // bonds in no ring, each tier in canonical order. A benzene ring next to a quinoid alternative keeps its
    // own Kekulé structure this way, and perception sees the sextet. The ring
    // size of a bond is the length of the shortest cycle through it, which
    // depends on the graph alone (a smallest set of smallest rings would not).
    let ring_size: Vec<usize> = edges
        .iter()
        .map(|&(a, b)| shortest_cycle_through(&neighbours, a, b, MAX_RING_SIZE))
        .collect();
    let mut order: Vec<usize> = (0..edges.len()).collect();
    order.sort_by_key(|&edge| {
        let (a, b) = edges[edge];
        let size = ring_size[edge];
        (
            size.abs_diff(BENZENOID_RING_SIZE),
            size,
            rank[a].min(rank[b]),
            rank[a].max(rank[b]),
        )
    });
    let priority: Vec<(usize, bool)> = order.iter().map(|&edge| (edge, true)).collect();
    let degree: Vec<usize> = (0..n).map(|atom| usize::from(matched[atom])).collect();
    let Some(taken) = crate::molecule::matching::lexicographic_degree_constrained_subgraph(
        n, &edges, &degree, &priority,
    ) else {
        // The written placement is a perfect matching of these atoms, so this
        // has a solution; should it not, the written placement is kept.
        return Vec::new();
    };
    let partner_of = |a: usize, b: usize| {
        edges
            .iter()
            .position(|&edge| edge == (a.min(b), a.max(b)))
            .is_some_and(|index| taken[index])
    };

    let mut changed = Vec::new();
    for &(a, b) in &edges {
        let paired = partner_of(a, b);
        let wanted = if paired {
            BondOrder::Double
        } else {
            BondOrder::Single
        };
        let written = bond_order_between(molecule, a, b);
        if written != Some(wanted) {
            changed.push(WrittenOrder {
                first: a,
                second: b,
                order: written.unwrap_or(BondOrder::Single),
            });
            set_order(molecule, a, b, wanted);
        }
    }
    changed
}

/// Puts back the written order of every changed bond whose alternating
/// component touches no atom in `keep_canonical`.
///
/// The written and the canonical Kekulé structure differ on vertex-disjoint
/// alternating cycles. A cycle through an aromatic atom is a difference of
/// notation and stays canonical. A cycle that touches no aromatic atom is a
/// difference SMILES semantics keeps, as in a non-aromatic conjugated ring,
/// and gets its written placement back. No atom of such a cycle is aromatic,
/// and the double bonds of aromatic atoms are not part of it, so restoring it
/// cannot change what was perceived.
pub fn restore_written_outside<M: MoleculeCore + ?Sized>(
    molecule: &mut M,
    changed: &[WrittenOrder],
    keep_canonical: &[bool],
) {
    if changed.is_empty() {
        return;
    }
    let n = molecule.atomic_numbers().len();
    let mut parent: Vec<usize> = (0..n).collect();
    for written in changed {
        union(&mut parent, written.first, written.second);
    }
    let mut touches = vec![false; n];
    for written in changed {
        for atom in [written.first, written.second] {
            if keep_canonical.get(atom).copied().unwrap_or(false) {
                let root = find(&mut parent, atom);
                touches[root] = true;
            }
        }
    }
    let restore_these: Vec<WrittenOrder> = changed
        .iter()
        .copied()
        .filter(|written| {
            let root = find(&mut parent, written.first);
            !touches[root]
        })
        .collect();
    restore(molecule, &restore_these);
}

fn restore<M: MoleculeCore + ?Sized>(molecule: &mut M, changed: &[WrittenOrder]) {
    for written in changed {
        set_order(molecule, written.first, written.second, written.order);
    }
}

fn bond_order_between<M: MoleculeCore + ?Sized>(
    molecule: &M,
    a: usize,
    b: usize,
) -> Option<BondOrder> {
    molecule
        .get_atom_bonds(a)?
        .iter()
        .find(|bond| bond.target() == b)
        .map(|bond| bond.bond_order())
}

fn set_order<M: MoleculeCore + ?Sized>(
    molecule: &mut M,
    first: usize,
    second: usize,
    order: BondOrder,
) {
    for (from, to) in [(first, second), (second, first)] {
        if let Some(bonds) = molecule.atom_bonds_mut().get_mut(from) {
            for bond in bonds.iter_mut() {
                if bond.target() == to {
                    bond.bond_order = order;
                }
            }
        }
    }
}

fn find(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

fn union(parent: &mut [usize], a: usize, b: usize) -> bool {
    let (ra, rb) = (find(parent, a), find(parent, b));
    if ra == rb {
        return false;
    }
    parent[ra.max(rb)] = ra.min(rb);
    true
}

/// Ring sizes beyond this are treated as no ring; it matches the longest cycle
/// aromaticity perception considers (`AROMATIC_PATH_DEPTH`).
const MAX_RING_SIZE: usize = 24;

/// The ring size whose bonds are offered double bonds first. Rings are offered
/// by how far their size is from six, so a benzene ring keeps its sextet before
/// a fused four- or eight-membered ring, which would be antiaromatic, takes a
/// double bond (biphenylene, dibenzocyclooctatetraene).
const BENZENOID_RING_SIZE: usize = 6;

/// Length of the shortest cycle through the edge `a`--`b`, or `usize::MAX` when
/// there is none of at most `limit` atoms: one plus the shortest path from `a`
/// to `b` that avoids the edge, by breadth-first search.
fn shortest_cycle_through(neighbours: &[Vec<usize>], a: usize, b: usize, limit: usize) -> usize {
    let mut distance = vec![usize::MAX; neighbours.len()];
    let mut queue = std::collections::VecDeque::new();
    distance[a] = 0;
    queue.push_back(a);
    while let Some(atom) = queue.pop_front() {
        if distance[atom] + 1 >= limit {
            break;
        }
        for &next in &neighbours[atom] {
            if atom == a && next == b {
                continue;
            }
            if distance[next] == usize::MAX {
                distance[next] = distance[atom] + 1;
                if next == b {
                    return distance[next] + 1;
                }
                queue.push_back(next);
            }
        }
    }
    usize::MAX
}

/// Whether the graph on `n` vertices with these edges contains a cycle.
fn has_cycle(n: usize, edges: &[(usize, usize)]) -> bool {
    let mut parent: Vec<usize> = (0..n).collect();
    edges.iter().any(|&(a, b)| !union(&mut parent, a, b))
}

/// Canonical rank of every atom, atoms coloured by `colors`: isomorphic inputs
/// with corresponding colours get ranks that correspond under an isomorphism.
fn canonical_ranks<C: Ord + Clone>(colors: &[C], neighbours: &[Vec<usize>]) -> Vec<usize> {
    let n = colors.len();
    if n == 0 {
        return Vec::new();
    }
    let bits = usize::BITS as usize;
    let words = n.div_ceil(bits);
    let mut matrix = vec![0usize; n * words];
    for (a, list) in neighbours.iter().enumerate() {
        for &b in list {
            matrix[a * words + b / bits] |= 1usize << (bits - 1 - b % bits);
        }
    }
    let mut distinct: Vec<C> = colors.to_vec();
    distinct.sort_unstable();
    distinct.dedup();
    let color_index: Vec<u32> = colors
        .iter()
        .map(|color| distinct.binary_search(color).unwrap_or(0) as u32)
        .collect();
    let mut manager = canonaut::structs::CanonautManager::new(n);
    manager.canonize_with_colors(&matrix, &color_index);
    let mut rank = vec![0; n];
    for (position, &atom) in manager.labeling().iter().enumerate() {
        rank[atom as usize] = position;
    }
    rank
}

/// Which bonds of a molecule change their order between its Kekulé structures.
///
/// Every bond between atoms with π bonds falls into one of two classes: of one
/// order in every Kekulé structure, or of different orders in different ones.
/// The second are the *alternating* bonds, and their connected components are
/// the resonance components. See [`kekule_classes`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct KekuleClasses {
    /// Whether each atom has π bonds that the classification may move.
    pub matched: Vec<bool>,
    /// The alternating bonds, each `(low, high)`, ascending.
    pub alternating: Vec<(usize, usize)>,
    /// The resonance component of each atom, numbered by its lowest atom, or
    /// `usize::MAX` for an atom with no alternating bond.
    pub component: Vec<usize>,
}

impl KekuleClasses {
    /// Whether the bond `a`--`b` is alternating.
    pub fn is_alternating(&self, a: usize, b: usize) -> bool {
        self.alternating
            .binary_search(&(a.min(b), a.max(b)))
            .is_ok()
    }
}

/// The number of π bonds each atom has in a Kekulé structure: one per double
/// bond, two per triple bond. Every Kekulé structure of one molecule gives each
/// atom the same number, because its hydrogens, charge and unpaired electrons
/// are fixed; only where the bonds go differs.
pub fn pi_units<M: MoleculeCore + ?Sized>(molecule: &M) -> Vec<u8> {
    (0..molecule.atomic_numbers().len())
        .map(|atom| {
            molecule
                .get_atom_bonds(atom)
                .unwrap_or_default()
                .iter()
                .map(|bond| match bond.bond_order() {
                    BondOrder::Double => 1u8,
                    BondOrder::Triple => 2,
                    _ => 0,
                })
                .sum()
        })
        .collect()
}

/// [`KekuleClasses`] of a molecule given in Kekulé form.
///
/// The Kekulé structures of a molecule are the ways to place its π bonds so
/// that every atom keeps its number of π bonds ([`pi_units`]): the exact-degree
/// subgraphs (f-factors) of the multigraph in which a bond offers up to two π
/// units. A bond alternates if its order differs between two of them. That is
/// decided exactly, without enumerating the structures: the order of a bond is
/// forced to each other value in turn and the rest is solved as an f-factor
/// ([`crate::molecule::matching::degree_constrained_subgraph_with`], Tutte's
/// reduction to a perfect matching; Lovász and Plummer, *Matching Theory*,
/// 1986, ch. 10). Every solution found also shows every other bond whose order
/// it changes to be alternating.
///
/// Atoms with a metal's undefined valence and the two atoms of a double bond
/// with a stated geometry keep their bonds as written. The result depends on
/// the set of Kekulé structures only, not on the one given.
///
/// Complexity: at most two f-factor solves per bond on a cycle, each
/// `O(V E)` on the gadget graph; a molecule whose free bonds form a forest has
/// exactly one structure and is classified without a solve.
pub fn kekule_classes<M: MoleculeCore + ?Sized>(molecule: &M) -> KekuleClasses {
    let n = molecule.atomic_numbers().len();
    let units = pi_units(molecule);
    let states_geometry = |atom: usize| {
        molecule.chiral_classes().is_some_and(|classes| {
            matches!(
                classes.get(atom),
                Some(ChiralClass::CisTransClockwise | ChiralClass::CisTransCounterclockwise)
            )
        })
    };
    let mut fixed = vec![false; n];
    for atom in 0..n {
        if !states_geometry(atom) {
            continue;
        }
        fixed[atom] = true;
        for bond in molecule.get_atom_bonds(atom).unwrap_or_default() {
            if bond.bond_order() == BondOrder::Double {
                fixed[bond.target()] = true;
            }
        }
    }
    let participates: Vec<bool> = (0..n)
        .map(|atom| units[atom] > 0 && !fixed[atom] && pi_demand(molecule, atom).is_some())
        .collect();
    // Free bonds join two participating atoms; the π units an atom has on its
    // other bonds are spent before the problem is set up.
    let mut required: Vec<usize> = units.iter().map(|&u| u as usize).collect();
    let mut bonds: Vec<(usize, usize, usize, usize)> = Vec::new(); // (a, b, capacity, written)
    for atom in 0..n {
        for bond in molecule.get_atom_bonds(atom).unwrap_or_default() {
            let target = bond.target();
            let written = match bond.bond_order() {
                BondOrder::Single => 0,
                BondOrder::Double => 1,
                BondOrder::Triple => 2,
                _ => continue,
            };
            if participates[atom] && participates.get(target) == Some(&true) {
                if atom < target {
                    let capacity = 2.min(units[atom] as usize).min(units[target] as usize);
                    bonds.push((atom, target, capacity, written));
                }
            } else {
                required[atom] = required[atom].saturating_sub(written);
            }
        }
    }
    bonds.retain(|&(_, _, capacity, _)| capacity > 0);
    bonds.sort_unstable();
    let matched: Vec<bool> = (0..n)
        .map(|atom| participates[atom] && required[atom] > 0)
        .collect();
    let mut classes = KekuleClasses {
        matched,
        alternating: Vec::new(),
        component: vec![usize::MAX; n],
    };
    let simple: Vec<(usize, usize)> = bonds.iter().map(|&(a, b, _, _)| (a, b)).collect();
    if !has_cycle(n, &simple) {
        return classes;
    }

    let decided = alternating_without_odd_cycles(n, &bonds, &required);
    let mut alternating: Vec<bool> = decided.iter().map(|d| *d == Some(true)).collect();
    if decided.contains(&None) {
        // One solver edge per π unit a bond can carry, consecutive per bond.
        let mut edges: Vec<(usize, usize)> = Vec::new();
        let mut first_edge = Vec::with_capacity(bonds.len());
        let mut hint: Vec<bool> = Vec::new();
        for &(a, b, capacity, written) in &bonds {
            first_edge.push(edges.len());
            for unit in 0..capacity {
                edges.push((a, b));
                hint.push(unit < written);
            }
        }
        let order_in = |selection: &[bool], index: usize| -> usize {
            let (_, _, capacity, _) = bonds[index];
            (0..capacity)
                .filter(|&unit| selection[first_edge[index] + unit])
                .count()
        };
        let on_cycle = edges_on_cycles(n, &simple);
        let mut forced: Vec<Option<bool>> = vec![None; edges.len()];
        for index in 0..bonds.len() {
            if alternating[index] || decided[index].is_some() {
                continue;
            }
            let (_, _, capacity, written) = bonds[index];
            if !on_cycle[index] {
                // A bridge of the free graph: its order is fixed by the degrees on
                // either side only up to a change of two, which needs capacity two.
                if capacity < 2 {
                    continue;
                }
            }
            for order in (0..=capacity).filter(|&order| order != written) {
                for unit in 0..capacity {
                    forced[first_edge[index] + unit] = Some(unit < order);
                }
                let solution = crate::molecule::matching::degree_constrained_subgraph_with(
                    n,
                    &edges,
                    &required,
                    &forced,
                    Some(&hint),
                );
                for unit in 0..capacity {
                    forced[first_edge[index] + unit] = None;
                }
                if let Some(selection) = solution {
                    for (other, &(_, _, _, other_written)) in bonds.iter().enumerate() {
                        if order_in(&selection, other) != other_written {
                            alternating[other] = true;
                        }
                    }
                    break;
                }
            }
        }
    }
    for (index, &(a, b, _, _)) in bonds.iter().enumerate() {
        if alternating[index] {
            classes.alternating.push((a, b));
        }
    }
    let mut parent: Vec<usize> = (0..n).collect();
    for &(a, b) in &classes.alternating {
        union(&mut parent, a, b);
    }
    for &(a, b) in &classes.alternating {
        for atom in [a, b] {
            classes.component[atom] = find(&mut parent, atom);
        }
    }
    classes
}

/// Which free bonds alternate, decided for every connected part of the free
/// graph that is bipartite; `None` for the bonds of the other parts. `bonds`
/// holds `(a, b, capacity, written)` and `required` the π units each atom
/// places on them.
///
/// In a bipartite graph the structures are the integral flows from one side to
/// the other. Two of them differ by cycles of the residual graph of the
/// written one, in which an unused bond points from the first side to the
/// second and a used bond back. A bond therefore alternates exactly if its ends
/// share a strongly connected component (Tassa, *Theor. Comput. Sci.* 2012,
/// 423, 50-58, doi:10.1016/j.tcs.2011.12.071, for perfect matchings). This needs a residual graph without
/// two-cycles, so a part with a partly filled bond (a cumulated double bond)
/// is left undecided, and so is one whose written bonds do not add up to
/// `required`. A bond to an atom with no units to place is never used.
///
/// Complexity: `O(V + E)`.
fn alternating_without_odd_cycles(
    n: usize,
    bonds: &[(usize, usize, usize, usize)],
    required: &[usize],
) -> Vec<Option<bool>> {
    const UNSEEN: usize = usize::MAX;
    let mut decided = vec![None; bonds.len()];
    // Neighbours of each atom over the usable bonds, stored consecutively.
    let mut start = vec![0usize; n + 1];
    let mut placed = vec![0usize; n];
    for (index, &(a, b, _, written)) in bonds.iter().enumerate() {
        placed[a] += written;
        placed[b] += written;
        if required[a] == 0 || required[b] == 0 {
            decided[index] = Some(false);
        } else {
            start[a + 1] += 1;
            start[b + 1] += 1;
        }
    }
    for atom in 0..n {
        start[atom + 1] += start[atom];
    }
    let mut next = start.clone();
    let mut neighbours = vec![(0usize, 0usize); start[n]];
    for (index, &(a, b, _, _)) in bonds.iter().enumerate() {
        if decided[index].is_none() {
            neighbours[next[a]] = (b, index);
            next[a] += 1;
            neighbours[next[b]] = (a, index);
            next[b] += 1;
        }
    }

    let mut second_side = vec![false; n];
    let mut part = vec![UNSEEN; n];
    let mut part_ok: Vec<bool> = Vec::new();
    let mut stack: Vec<usize> = Vec::new();
    for root in 0..n {
        if part[root] != UNSEEN || start[root] == start[root + 1] {
            continue;
        }
        let id = part_ok.len();
        let mut ok = true;
        part[root] = id;
        stack.push(root);
        while let Some(atom) = stack.pop() {
            ok &= placed[atom] == required[atom];
            for &(other, index) in &neighbours[start[atom]..start[atom + 1]] {
                let (_, _, capacity, written) = bonds[index];
                ok &= written == 0 || written == capacity;
                if part[other] == UNSEEN {
                    part[other] = id;
                    second_side[other] = !second_side[atom];
                    stack.push(other);
                } else {
                    ok &= second_side[other] != second_side[atom];
                }
            }
        }
        part_ok.push(ok);
    }

    // Tarjan's strongly connected components on the residual graph, iterative.
    let mut order = vec![UNSEEN; n];
    let mut low = vec![0usize; n];
    let mut strong = vec![UNSEEN; n];
    let mut open: Vec<usize> = Vec::new();
    let mut calls: Vec<(usize, usize)> = Vec::new();
    let mut counter = 0;
    for root in 0..n {
        if part[root] == UNSEEN || !part_ok[part[root]] || order[root] != UNSEEN {
            continue;
        }
        order[root] = counter;
        low[root] = counter;
        counter += 1;
        open.push(root);
        calls.push((root, start[root]));
        while let Some(&mut (atom, ref mut position)) = calls.last_mut() {
            if *position < start[atom + 1] {
                let (other, index) = neighbours[*position];
                *position += 1;
                let used = bonds[index].3 > 0;
                if used != second_side[atom] {
                    continue;
                }
                if order[other] == UNSEEN {
                    order[other] = counter;
                    low[other] = counter;
                    counter += 1;
                    open.push(other);
                    calls.push((other, start[other]));
                } else if strong[other] == UNSEEN {
                    low[atom] = low[atom].min(order[other]);
                }
            } else {
                calls.pop();
                if let Some(&(parent, _)) = calls.last() {
                    low[parent] = low[parent].min(low[atom]);
                }
                if low[atom] == order[atom] {
                    while let Some(member) = open.pop() {
                        strong[member] = atom;
                        if member == atom {
                            break;
                        }
                    }
                }
            }
        }
    }
    for (index, &(a, b, _, _)) in bonds.iter().enumerate() {
        if decided[index].is_none() && part_ok[part[a]] {
            decided[index] = Some(strong[a] == strong[b]);
        }
    }
    decided
}

/// Whether each edge lies on a cycle, that is, is not a bridge (Tarjan's
/// low-link method, iterative; `O(V + E)`).
fn edges_on_cycles(n: usize, edges: &[(usize, usize)]) -> Vec<bool> {
    let mut adjacency: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n];
    for (index, &(a, b)) in edges.iter().enumerate() {
        adjacency[a].push((b, index));
        adjacency[b].push((a, index));
    }
    let mut order = vec![usize::MAX; n];
    let mut low = vec![0usize; n];
    let mut on_cycle = vec![true; edges.len()];
    let mut counter = 0;
    for root in 0..n {
        if order[root] != usize::MAX || adjacency[root].is_empty() {
            continue;
        }
        // (vertex, edge it was entered by, next adjacency position)
        let mut stack: Vec<(usize, usize, usize)> = vec![(root, usize::MAX, 0)];
        order[root] = counter;
        low[root] = counter;
        counter += 1;
        while let Some(&mut (vertex, entered_by, ref mut position)) = stack.last_mut() {
            if let Some(&(next, edge)) = adjacency[vertex].get(*position) {
                *position += 1;
                if edge == entered_by {
                    continue;
                }
                if order[next] == usize::MAX {
                    order[next] = counter;
                    low[next] = counter;
                    counter += 1;
                    stack.push((next, edge, 0));
                } else {
                    low[vertex] = low[vertex].min(order[next]);
                }
            } else {
                stack.pop();
                if let Some(&(parent, _, _)) = stack.last() {
                    low[parent] = low[parent].min(low[vertex]);
                    if low[vertex] > order[parent] {
                        on_cycle[entered_by] = false;
                    }
                }
            }
        }
    }
    on_cycle
}

/// Whether each atom has a bond that alternates between the molecule's Kekulé
/// structures ([`kekule_classes`]). Rules that read an atom's bond orders, such
/// as the semipolar normal form, leave such an atom alone, because its orders
/// are a matter of which structure was written.
pub fn atoms_with_alternating_bonds<M: MoleculeCore + ?Sized>(molecule: &M) -> Vec<bool> {
    let classes = kekule_classes(molecule);
    let mut alternating = vec![false; molecule.atomic_numbers().len()];
    for &(a, b) in &classes.alternating {
        alternating[a] = true;
        alternating[b] = true;
    }
    alternating
}
