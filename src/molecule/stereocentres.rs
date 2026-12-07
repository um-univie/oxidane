//! Tetrahedral stereocentre perception, assigned or not.
//!
//! An atom is a stereocentre when swapping two of its ligands gives a
//! different molecule. Two tests decide that from the graph alone:
//!
//! - **Distinct ligands.** The candidate is given a colour of its own and
//!   colour refinement runs from there; the atom qualifies when its four
//!   ligands (three plus a lone pair for P, As and sulfoxide S) end up with
//!   four different colours. Individualising the centre is what lets
//!   refinement see each ligand as a branch rooted at the centre.
//! - **Ring pairs.** In 1,4-dimethylcyclohexane neither ring carbon has
//!   distinct ligands, yet cis and trans differ. A ring atom whose two ring
//!   neighbours tie, and whose other two ligands differ from each other and
//!   from that pair, qualifies when the same ring holds another such atom or
//!   a stereocentre found by the first test.
//!
//! Colour refinement can merge ligands that no automorphism exchanges, in
//! highly regular graphs; such a centre is then missed rather than invented.
//! Nitrogen with three neighbours is not reported (it inverts), nor are
//! stereogenic double bonds or allenes.
use crate::molecule::base::MoleculeCore;
use crate::molecule::bond::BondOrder;
use crate::molecule::chirality::ChiralClass;
use crate::molecule::cip::CipConfig;
use crate::molecule::molecular_graph::MolecularGraph;
use crate::molecule::topology::smallest_rings;
use rustc_hash::FxHashMap;

/// An atom's colour with its sorted (bond order, neighbour colour) pairs.
type Signature = (u64, Vec<(u8, u64)>);

/// One tetrahedral stereocentre.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Stereocentre {
    pub atom: usize,
    /// The molecule stores a configuration for this atom.
    pub assigned: bool,
    /// The CIP descriptor of an assigned centre, when the rules settle one.
    pub cip: Option<CipConfig>,
}

impl MolecularGraph {
    /// Tetrahedral stereocentres in atom order; unassigned ones only when asked.
    ///
    /// ```
    /// # use oxidane::prelude::*;
    /// let m = MolecularGraph::from_smiles_single("C[C@H](N)C(O)CC").unwrap();
    /// let centres = m.tetrahedral_stereocentres(true);
    /// assert_eq!(centres.iter().map(|c| (c.atom, c.assigned)).collect::<Vec<_>>(),
    ///            vec![(1, true), (3, false)]);
    /// ```
    pub fn tetrahedral_stereocentres(&self, include_unassigned: bool) -> Vec<Stereocentre> {
        let found = perceive(self);
        let assigned = |i: usize| matches!(self.get_chiral_class(i), ChiralClass::TH(1 | 2));
        let labels = if found.iter().any(|&i| assigned(i)) {
            self.assign_cip_configs()
        } else {
            Vec::new()
        };
        found
            .into_iter()
            .filter(|&i| include_unassigned || assigned(i))
            .map(|atom| Stereocentre {
                atom,
                assigned: assigned(atom),
                cip: labels
                    .get(atom)
                    .copied()
                    .filter(|c| assigned(atom) && *c != CipConfig::None),
            })
            .collect()
    }
}

/// Number of lone-pair "ligands" a tetrahedral candidate carries, if any.
fn candidate(m: &MolecularGraph, i: usize) -> Option<usize> {
    let z = m.atomic_numbers()[i];
    let q = m.charges()[i];
    let bonds = &m.atom_bonds()[i];
    let single = bonds.iter().all(|b| b.bond_order() == BondOrder::Single);
    let hydrogens = bonds
        .iter()
        .filter(|b| m.atomic_numbers()[b.target()] == 1)
        .count();
    if hydrogens > 1 {
        return None;
    }
    match (z, bonds.len(), q) {
        (6 | 14 | 32 | 50, 4, 0) | (7 | 15 | 33, 4, 1) | (5, 4, -1) if single => Some(0),
        (15 | 33, 3, 0) if single => Some(1),
        // Phosphates, phosphonates and phosphine oxides: P(=X) with four ligands.
        (15 | 33, 4, 0) => {
            let doubles = bonds
                .iter()
                .filter(|b| b.bond_order() == BondOrder::Double)
                .count();
            (doubles == 1
                && bonds
                    .iter()
                    .all(|b| matches!(b.bond_order(), BondOrder::Single | BondOrder::Double)))
            .then_some(0)
        }
        // Sulfoxides and selenoxides, written S=O or [S+][O-].
        (16 | 34, 3, 0) => {
            let doubles = bonds
                .iter()
                .filter(|b| b.bond_order() == BondOrder::Double)
                .count();
            (doubles == 1
                && bonds
                    .iter()
                    .all(|b| matches!(b.bond_order(), BondOrder::Single | BondOrder::Double)))
            .then_some(1)
        }
        (16 | 34, 3, 1) if single => Some(1),
        _ => None,
    }
}

/// Colour refinement with `centre` individualised; returns stable colours.
fn refine(m: &MolecularGraph, centre: usize, initial: &[u64]) -> Vec<u64> {
    let n = m.len();
    let mut colours: Vec<u64> = initial.to_vec();
    colours[centre] = u64::MAX;
    let mut classes = count(&colours);
    loop {
        let signatures: Vec<Signature> = (0..n)
            .map(|i| {
                let lone = terminal_chalcogen(m, i);
                let mut around: Vec<(u8, u64)> = m.atom_bonds()[i]
                    .iter()
                    .filter(|b| !(lone && m.atomic_numbers()[b.target()] == 1))
                    .map(|b| {
                        let order = if terminal_chalcogen(m, i) || terminal_chalcogen(m, b.target())
                        {
                            0
                        } else {
                            order_code(b.bond_order())
                        };
                        (order, colours[b.target()])
                    })
                    .collect();
                around.sort_unstable();
                (colours[i], around)
            })
            .collect();
        let mut ids: FxHashMap<&Signature, u64> = FxHashMap::default();
        let mut sorted: Vec<_> = signatures.iter().collect();
        sorted.sort_unstable();
        sorted.dedup();
        for (k, s) in sorted.into_iter().enumerate() {
            ids.insert(s, k as u64);
        }
        let next: Vec<u64> = signatures.iter().map(|s| ids[s]).collect();
        let next_classes = count(&next);
        colours = next;
        if next_classes == classes {
            return colours;
        }
        classes = next_classes;
    }
}

/// A lone O, S, Se or Te: X=, X- and XH read alike, as resonance and proton
/// exchange make them (the O of P(=O)[O-] or P(=O)O, a carboxylate's two O).
fn terminal_chalcogen(m: &MolecularGraph, i: usize) -> bool {
    matches!(m.atomic_numbers()[i], 8 | 16 | 34 | 52)
        && m.atom_bonds()[i]
            .iter()
            .filter(|b| m.atomic_numbers()[b.target()] != 1)
            .count()
            == 1
}

fn count(colours: &[u64]) -> usize {
    let mut seen: Vec<u64> = colours.to_vec();
    seen.sort_unstable();
    seen.dedup();
    seen.len()
}

fn order_code(order: BondOrder) -> u8 {
    match order {
        BondOrder::Single => 1,
        BondOrder::Double => 2,
        BondOrder::Triple => 3,
        BondOrder::Aromatic => 4,
        BondOrder::Quadruple => 5,
        BondOrder::Coordinate | BondOrder::CoordinateIn => 6,
        #[allow(unreachable_patterns)]
        _ => 0,
    }
}

fn perceive(m: &MolecularGraph) -> Vec<usize> {
    let n = m.len();
    let initial: Vec<u64> = (0..n)
        .map(|i| {
            let z = m.atomic_numbers()[i] as u64;
            let q = if terminal_chalcogen(m, i) {
                128
            } else {
                (m.charges()[i] as i64 + 128) as u64
            };
            let iso = m.get_isotope(i).unwrap_or(0) as u64;
            let deg = if terminal_chalcogen(m, i) {
                1
            } else {
                m.atom_bonds()[i].len() as u64
            };
            let aromatic = m.is_atom_aromatic(i) as u64;
            z | q << 8 | iso << 16 | deg << 32 | aromatic << 40
        })
        .collect();
    let mut centres = vec![false; n];
    // Ring-pair candidates: (atom, the two tied ring neighbours).
    let mut pairs: Vec<(usize, usize, usize)> = Vec::new();
    #[allow(clippy::needless_range_loop)]
    for i in 0..n {
        let Some(lone_pairs) = candidate(m, i) else {
            continue;
        };
        let colours = refine(m, i, &initial);
        let mut ligands: Vec<(u64, usize)> = m.atom_bonds()[i]
            .iter()
            .map(|b| (colours[b.target()], b.target()))
            .collect();
        ligands.sort_unstable();
        let ties: Vec<_> = ligands
            .windows(2)
            .filter(|w| w[0].0 == w[1].0)
            .map(|w| (w[0].1, w[1].1))
            .collect();
        match ties.len() {
            0 => centres[i] = true,
            // A tied pair of three equal ligands would show as two windows.
            1 if lone_pairs == 0 || ligands.len() == 3 => pairs.push((i, ties[0].0, ties[0].1)),
            _ => {}
        }
    }
    if !pairs.is_empty() {
        let rings = smallest_rings(m);
        let ring_of = |&(i, a, b): &(usize, usize, usize)| -> Vec<usize> {
            rings
                .iter()
                .enumerate()
                .filter(|(_, r)| r.contains(&i) && r.contains(&a) && r.contains(&b))
                .map(|(k, _)| k)
                .collect()
        };
        let pair_rings: Vec<Vec<usize>> = pairs.iter().map(ring_of).collect();
        loop {
            let mut changed = false;
            for (p, &(i, _, _)) in pairs.iter().enumerate() {
                if centres[i] {
                    continue;
                }
                let partnered = pair_rings[p].iter().any(|&k| {
                    rings[k].iter().any(|&j| {
                        j != i
                            && (centres[j]
                                || pairs
                                    .iter()
                                    .zip(&pair_rings)
                                    .any(|(&(o, _, _), rs)| o == j && rs.contains(&k)))
                    })
                });
                if partnered {
                    centres[i] = true;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
    }
    (0..n).filter(|&i| centres[i]).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn centres(smiles: &str) -> Vec<(usize, bool)> {
        let fragments = MolecularGraph::from_smiles(smiles).unwrap();
        let m = MolecularGraph::combine(&fragments.iter().collect::<Vec<_>>());
        m.tetrahedral_stereocentres(true)
            .into_iter()
            .map(|c| (c.atom, c.assigned))
            .collect()
    }

    #[test]
    fn simple_and_symmetric_centres() {
        assert_eq!(centres("CC(O)CC"), vec![(1, false)]);
        assert_eq!(centres("CC(O)C"), vec![]);
        assert_eq!(centres("CC(C)(C)C"), vec![]);
        assert_eq!(centres("N[C@@H](C)C(=O)O"), vec![(1, true)]);
        // A tag on a centre that is not stereogenic is not reported.
        assert_eq!(centres("C[C@H](C)O"), vec![]);
        // meso-tartaric acid: both centres are stereogenic.
        assert_eq!(centres("OC(=O)C(O)C(O)C(=O)O").len(), 2);
    }

    #[test]
    fn ring_pairs_and_heteroatoms() {
        assert_eq!(centres("CC1CCC(C)CC1"), vec![(1, false), (4, false)]);
        assert_eq!(centres("OC1CCCCC1"), vec![]);
        assert_eq!(centres("CC1CCCC(C)C1").len(), 2);
        assert_eq!(centres("C[S](=O)CC"), vec![(1, false)]);
        assert_eq!(centres("CP(CC)c1ccccc1"), vec![(1, false)]);
        assert_eq!(centres("CN(CC)C(C)C"), vec![]);
        // A phosphate triester is stereogenic; a diester anion is not.
        assert_eq!(centres("COP(=O)(OCC)OCCC"), vec![(2, false)]);
        assert_eq!(centres("COP(=O)([O-])OCC"), vec![]);
        assert_eq!(centres("COP(=O)(O)OCC"), vec![]);
    }

    #[test]
    fn steroid_core() {
        // Cholic acid: 11 stereocentres.
        let smiles = "CC(CCC(=O)O)C1CCC2C1(C(CC3C2C(CC4C3(CCC(C4)O)C)O)O)C";
        assert_eq!(centres(smiles).len(), 11);
    }

    #[test]
    fn cip_labels_on_assigned_centres() {
        let m = MolecularGraph::from_smiles_single("N[C@@H](C)C(=O)O").unwrap();
        let c = m.tetrahedral_stereocentres(false);
        assert_eq!(c[0].cip, Some(CipConfig::S));
        let m = MolecularGraph::from_smiles_single("NC(C)C(=O)O").unwrap();
        assert_eq!(m.tetrahedral_stereocentres(false), vec![]);
        assert_eq!(m.tetrahedral_stereocentres(true)[0].cip, None);
    }
}
