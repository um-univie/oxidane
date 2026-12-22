use crate::molecule::base::CoreInternals;
use crate::{
    molecule::{
        bond::{BondOrder, BondTarget},
        molecular_geometry::MolecularGeometry,
        traits::*,
    },
    vector::Vector3D,
};

pub trait MoleculeChirality: MoleculeCore {
    /// Converts directional bonds (`/`, `\`) into per-atom cis/trans chirality
    /// classes for stereogenic double bonds.
    ///
    /// The two classes are set so that `class(a) != class(b)` holds exactly when
    /// the reference substituents of the two ends ([`cis_trans_reference`]) sit
    /// on opposite sides (trans) of the double bond — the invariant that `to_smiles` reads
    /// back to emit directional bonds and that canonization maintains.
    ///
    /// # Examples
    /// ```
    /// use oxidane::prelude::*;
    /// let mut mol = MolecularGraph::from_smiles_single("F/C=C/F").unwrap();
    /// assert_eq!(mol.to_smiles(), "F/C=C/F"); // trans-difluoroethene
    /// ```
    fn convert_directional_bonds_to_chiral(&mut self) {
        // The written side of a directional-bonded substituent relative to its
        // carbon: `/` is Up, `\` is Down; a substituent written before its carbon
        // reads the opposite way to one written after it (atoms are indexed in
        // written order, so `carbon < sub` means the carbon is written first).
        //
        // Every mark on the carbon is read, not only the first: its two
        // substituents sit on opposite sides of the double bond, so two marks
        // placing them on the same side contradict each other and say nothing
        // about the geometry. Such an end gives `None`, the bond gets no tag,
        // and the marks are spent as plain bonds below -- which is what RDKit
        // does. Taking the first mark instead invented a geometry PubChem's
        // `C(=C\1\C=CC...)` never stated.
        let side_of = |mol: &Self, carbon: usize| -> Option<(usize, bool)> {
            let mut first: Option<(usize, bool)> = None;
            for bond in mol.get_atom_bonds(carbon).unwrap_or_default().iter() {
                let order = bond.bond_order();
                if order == BondOrder::Up || order == BondOrder::Down {
                    let sub = bond.target();
                    let carbon_written_first = carbon < sub;
                    let up_side = if carbon_written_first {
                        order == BondOrder::Up
                    } else {
                        order == BondOrder::Down
                    };
                    match first {
                        None => first = Some((sub, up_side)),
                        Some((_, side)) if side == up_side => return None,
                        Some(_) => {}
                    }
                }
            }
            first
        };

        let first_single_neighbor = |mol: &Self, atom: usize, partner: usize| -> Option<usize> {
            cis_trans_reference(mol.get_atom_bonds(atom).unwrap_or_default(), partner)
        };

        let mut assignments: Vec<(usize, ChiralClass)> = Vec::new();
        let mut to_convert: Vec<usize> = Vec::new();
        let mut candidates: Vec<(usize, usize, bool)> = Vec::new();

        // What may end a bond whose geometry is a fact about the molecule: one
        // double bond, and room for the geometry to mean anything.
        //
        // Cis and trans are the two ways of arranging *one* substituent each
        // side of a double bond, so an end needs a double bond and at most two
        // other bonds. A hypervalent centre has neither: PubChem's
        // `N/N=N/N=I(=N/N=N/N)(=NN=N)/N=N/N` gives its iodine four double bonds
        // and four neighbours, and there is no cis or trans to be had there.
        //
        // The test has to be structural, and it was not. What decided it was
        // how many of the atom's double bonds happened to be written with
        // slashes on both ends, which is a fact about the writing: the same
        // iodine came back with a geometry when this crate rewrote the
        // molecule and without one when PubChem wrote it, the mark changed the
        // canonical invariants, and the canonical form of the canonical form
        // was not the canonical form. Twenty-seven records of the corpus are
        // this, and nine more of the permutation failures.
        //
        // The number of neighbours decides it, not the number of double
        // bonds: the phosphorus of `C/C=P(/C)=O` and of `C/C=[P+](/C)[O-]` is
        // one atom with the same three neighbours, and how its oxide is
        // written is a spelling of the same compound.
        let is_stereogenic_end = |mol: &Self, atom: usize| -> bool {
            mol.get_atom_bonds(atom)
                .is_some_and(|bonds| bonds.len() <= 3)
        };

        for a in 0..self.len() {
            // Every double bond at this atom, not merely the first. An atom can
            // carry two -- a phosphaalkene's phosphorus does -- and the one the
            // marks describe need not be the one listed first, so taking the
            // first read the geometry off an unmarked bond and found none.
            let partners: Vec<usize> = self
                .get_atom_bonds(a)
                .unwrap_or_default()
                .iter()
                .filter(|bo| bo.bond_order() == BondOrder::Double)
                .map(|bo| bo.target())
                .filter(|&target| target > a)
                .collect();
            // Every marked double bond is a candidate, so that an atom marked
            // as the end of two is seen as such and refused below, whichever
            // of its partners comes first in the numbering.
            for b in partners {
                let (Some((dir_a, up_a)), Some((dir_b, up_b))) =
                    (side_of(self, a), side_of(self, b))
                else {
                    continue; // both ends need a directional bond to be stereogenic
                };
                let (Some(sub_a0), Some(sub_b0)) = (
                    first_single_neighbor(self, a, b),
                    first_single_neighbor(self, b, a),
                ) else {
                    continue;
                };

                if !is_stereogenic_end(self, a) || !is_stereogenic_end(self, b) {
                    continue;
                }

                let side_a0 = if sub_a0 == dir_a { up_a } else { !up_a };
                let side_b0 = if sub_b0 == dir_b { up_b } else { !up_b };
                let trans = side_a0 != side_b0;

                candidates.push((a, b, trans));
            }
        }

        // A cis/trans tag is stored on an atom, so an atom can hold the
        // geometry of one double bond and no more. In a cumulene every centre
        // ends two of them -- PubChem writes `CI=I(=I(=I(=C)\\C)/C)\\C`, four
        // iodines in a row -- and the second assignment overwrote the first,
        // leaving a tag that described neither bond and a count of marks the
        // writer could not reproduce. Such a bond is refused rather than
        // guessed at, and refused from both sides so that the answer does not
        // depend on which was read first. A chlorine carrying `=O` and `=N`
        // keeps its geometry: only one of its two double bonds is marked, so
        // only one tag is asked for.
        // A double bond inside a small ring has its geometry forced by the ring
        // -- cyclohexene has no cis and trans to choose between -- so it is not
        // stereogenic and carries no tag. The writer has always known this and
        // refuses to mark such a bond; the reader did not, so a mark written
        // for a *neighbouring* bond was read as a geometry for the ring bond
        // too, and a molecule came back with one more stereogenic bond than it
        // went in with. A cyanine dye is the case the corpus found, and RDKit
        // reads the same five bonds either way. Seven is the usual cut-off:
        // beyond it a ring is slack enough for cis and trans to differ.
        const SMALLEST_STRAINED_RING: usize = 7;
        let ring_is_small = |mol: &Self, a: usize, b: usize| -> bool {
            let mut seen = vec![false; mol.len()];
            let mut frontier = vec![a];
            seen[a] = true;
            for step in 1..SMALLEST_STRAINED_RING {
                let mut next = Vec::new();
                for &atom in &frontier {
                    for bond in mol.get_atom_bonds(atom).unwrap_or_default() {
                        let target = bond.target();
                        if atom == a && target == b {
                            continue;
                        }
                        if target == b {
                            let _ = step;
                            return true;
                        }
                        if !seen[target] {
                            seen[target] = true;
                            next.push(target);
                        }
                    }
                }
                frontier = next;
            }
            false
        };
        candidates.retain(|&(a, b, _)| !ring_is_small(self, a, b));

        let mut ends = vec![0usize; self.len()];
        for &(a, b, _) in &candidates {
            ends[a] += 1;
            ends[b] += 1;
        }
        for (a, b, trans) in candidates {
            if ends[a] > 1 || ends[b] > 1 {
                continue;
            }
            assignments.push((a, ChiralClass::CisTransCounterclockwise));
            assignments.push((
                b,
                if trans {
                    ChiralClass::CisTransClockwise
                } else {
                    ChiralClass::CisTransCounterclockwise
                },
            ));
            to_convert.push(a);
            to_convert.push(b);
        }

        // An end whose marks contradict each other was refused above; its
        // marks say nothing, so they go back to being the single bonds they
        // stand on rather than lingering to be written out again.
        for atom in 0..self.len() {
            let marks = self
                .get_atom_bonds(atom)
                .unwrap_or_default()
                .iter()
                .filter(|bond| matches!(bond.bond_order(), BondOrder::Up | BondOrder::Down))
                .count();
            if marks >= 2 && side_of(self, atom).is_none() {
                to_convert.push(atom);
            }
        }

        for atom_idx in to_convert {
            self.convert_directional_to_single(atom_idx);
        }
        // Any mark this did not recognise as describing a double bond is still
        // sitting on a bond as an order, and `Up` is not an order anything
        // downstream knows what to do with: aromaticity perception does not
        // count it among a ring's bonds, so the ring comes up a bond short and
        // fails to kekulize -- the crate could not read back its own canonical
        // form for a thiophene with two exocyclic double bonds. Spend the rest
        // here, aromatic where the bond joins two aromatic atoms and single
        // otherwise.
        for atom in 0..self.len() {
            let leftovers: Vec<usize> = self
                .get_atom_bonds(atom)
                .unwrap_or_default()
                .iter()
                .filter(|bond| {
                    bond.bond_order() == BondOrder::Up || bond.bond_order() == BondOrder::Down
                })
                .map(|bond| bond.target())
                .collect();
            for target in leftovers {
                let order = if self.sits_in_an_aromatic_ring(atom)
                    && self.sits_in_an_aromatic_ring(target)
                {
                    BondOrder::Aromatic
                } else {
                    BondOrder::Single
                };
                for (from, to) in [(atom, target), (target, atom)] {
                    if let Some(bonds) = self.get_atom_bonds_mut(from) {
                        for bond in bonds {
                            if bond.target() == to
                                && (bond.bond_order() == BondOrder::Up
                                    || bond.bond_order() == BondOrder::Down)
                            {
                                bond.bond_order = order;
                            }
                        }
                    }
                }
            }
        }
        if assignments.is_empty() {
            return;
        }
        if self.chiral_classes().is_none() {
            self.initialize_chiral_classes();
        }
        let classes = self.chiral_classes_mut().unwrap();
        for (atom_idx, class) in assignments {
            classes[atom_idx] = class;
        }
    }

    /// Spends the directional bonds at an atom, now that their geometry has
    /// been read into a chirality class.
    ///
    /// A directional mark says which side a substituent is on; it is not itself
    /// a bond order, so once the geometry is recorded the bond goes back to
    /// what it would otherwise have been. That is a single bond -- unless the
    /// bond joins two aromatic atoms, in which case it was an aromatic bond
    /// carrying a mark, and making it single takes a bond out of the ring: the
    /// ring then has no Kekulé structure and the molecule will not parse.
    /// `C/C=C1\SC(=C/C)C=C1` canonizes to a thiophene with two exocyclic double
    /// bonds and a mark on a ring bond, and this crate could not read its own
    /// output back.
    fn convert_directional_to_single(&mut self, atom_idx: usize) {
        // Whether the bond a mark sits on was an aromatic one.
        //
        // `is_atom_aromatic` asks whether the atom still has an aromatic bond,
        // and that fails exactly where two marks meet: a ring atom whose ring
        // bonds *both* carry marks has no aromatic bond left to be recognised
        // by, so both of its bonds were restored as single, the ring came up
        // two bonds short, and it would not kekulize. An atom carrying two
        // directional bonds is in a ring of them, which is the case being
        // missed; one directional bond and no aromatic bond is an ordinary
        // substituent bond and stays single. `sits_in_an_aromatic_ring` is the
        // one place that asks this, so the pricing in `actual_valency` and the
        // order restored here agree; a copy here lacked its four-neighbour
        // guard and made the bonds of `N=P(/c1ccccc1)(\c2ccccc2)C`'s
        // phosphorus to two separate rings aromatic.
        let restored = |mol: &Self, from: usize, to: usize| {
            if mol.sits_in_an_aromatic_ring(from) && mol.sits_in_an_aromatic_ring(to) {
                BondOrder::Aromatic
            } else {
                BondOrder::Single
            }
        };

        let mut neighbors_to_change = Vec::new();
        for bond in self.get_atom_bonds(atom_idx).unwrap_or_default().iter() {
            if bond.bond_order() == BondOrder::Up || bond.bond_order() == BondOrder::Down {
                neighbors_to_change.push((bond.target(), restored(self, atom_idx, bond.target())));
            }
        }

        for &(neighbor, order) in &neighbors_to_change {
            if let Some(bonds) = self.get_atom_bonds_mut(atom_idx) {
                for bond in bonds {
                    if bond.target() == neighbor
                        && (bond.bond_order() == BondOrder::Up
                            || bond.bond_order() == BondOrder::Down)
                    {
                        bond.bond_order = order;
                    }
                }
            }
            // Only the bond back to this atom. Restoring every marked bond of
            // the neighbour gave its other marked bond this pair's order on
            // one side only: in `[H]\C/[b-]1:[C]=C:C/1=S` the boron's ring
            // closure came out aromatic from one end and single from the
            // other, and the two ends of one bond disagreed.
            if let Some(bonds) = self.get_atom_bonds_mut(neighbor) {
                for bond in bonds {
                    if bond.target() == atom_idx
                        && (bond.bond_order() == BondOrder::Up
                            || bond.bond_order() == BondOrder::Down)
                    {
                        bond.bond_order = order;
                    }
                }
            }
        }
    }
}

/// Represents the chirality of a molecule.
///
/// The definitions of the chiral classes are based on the following source:
///
/// <http://opensmiles.org/opensmiles.html>
#[derive(Debug, Default, Clone, Copy, Eq, PartialEq, Hash)]
pub enum ChiralClass {
    TH(u8), // @ 1..=2 1 = anti-clockwise, 2 = clockwise
    AL(u8), // @ 1..=2 1 = anti-clockwise, 2 = clockwise
    SP(u8), // @ 1..=3 1 = U, 2 = Z, 3 = 4
    TB(u8), // @ 1..=20
    OH(u8), // @ 1..=30
    CisTransClockwise,
    CisTransCounterclockwise,
    Clockwise, //
    Counterclockwise,
    #[default]
    None,
}

#[derive(Debug, Clone, Copy, Eq, PartialEq, Hash, PartialOrd, Ord)]
pub enum ChiralType {
    CisTrans = 1,
    // The following definitions are just kept for completeness
    TH = 2, // @ 1..=2 1 = anti-clockwise, 2 = clockwise
    AL = 3, // @ 1..=2 1 = anti-clockwise, 2 = clockwise
    SP = 4, // @ 1..=3 1 = U, 2 = Z, 3 = 4
    TB = 5, // @ 1..=20
    OH = 6, // @ 1..=30
    None = 7,
}

impl ChiralClass {
    /// Total-order key: `None` sorts first, then each class by kind and number.
    fn ordering_key(&self) -> (u8, u8) {
        match self {
            ChiralClass::None => (0, 0),
            ChiralClass::TH(n) => (1, *n),
            ChiralClass::AL(n) => (2, *n),
            ChiralClass::SP(n) => (3, *n),
            ChiralClass::TB(n) => (4, *n),
            ChiralClass::OH(n) => (5, *n),
            ChiralClass::CisTransClockwise => (6, 0),
            ChiralClass::CisTransCounterclockwise => (7, 0),
            ChiralClass::Clockwise => (8, 0),
            ChiralClass::Counterclockwise => (9, 0),
        }
    }
}

impl std::cmp::PartialOrd for ChiralClass {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl std::cmp::Ord for ChiralClass {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.ordering_key().cmp(&other.ordering_key())
    }
}

/// The substituents a cis/trans end's class is stated against: every
/// neighbour of the end except its double-bond partner, in bond listing
/// order. The class refers to the first of them.
///
/// Bond orders play no part. An end may carry a second double bond
/// (`C/C=P(/C)=O`), and whether that bond is written double or
/// charge-separated (`C/C=[P+](/C)[O-]`) is a spelling of one compound, so
/// the substituent a class refers to must not depend on it. For an end whose
/// only double bond is to its partner this is the first non-double
/// neighbour, as before.
pub(crate) fn cis_trans_substituents(
    bonds: &[BondTarget],
    partner: usize,
) -> impl Iterator<Item = usize> + '_ {
    bonds
        .iter()
        .map(|bond| bond.target())
        .filter(move |&target| target != partner)
}

/// The substituent a cis/trans end's class refers to; see
/// [`cis_trans_substituents`].
pub(crate) fn cis_trans_reference(bonds: &[BondTarget], partner: usize) -> Option<usize> {
    cis_trans_substituents(bonds, partner).next()
}

/// The partner of cis/trans end `end`: its double-bonded neighbour that also
/// carries a cis/trans class. An end with a second double bond (`P(=S)=C`)
/// has one partner only, the neighbour across the stereogenic bond.
pub(crate) fn cis_trans_partner<M: crate::molecule::base::MoleculeCore + ?Sized>(
    molecule: &M,
    end: usize,
) -> Option<usize> {
    let classes = molecule.chiral_classes()?;
    molecule.atom_bonds()[end]
        .iter()
        .filter(|bond| bond.bond_order() == BondOrder::Double)
        .map(|bond| bond.target())
        .find(|&target| {
            matches!(
                classes[target],
                ChiralClass::CisTransClockwise | ChiralClass::CisTransCounterclockwise
            )
        })
}

/// Parity (odd = `true`) of the permutation that reorders the sequence `from`
/// into the sequence `to`. Both must hold the same multiset of atom indices.
///
/// A tetrahedral chirality label flips whenever its neighbor listing is reordered
/// by an odd permutation, so this is the core primitive for converting a `@`/`@@`
/// tag between different neighbor orderings.
pub fn neighbor_permutation_is_odd(from: &[usize], to: &[usize]) -> bool {
    debug_assert_eq!(from.len(), to.len());
    // p[i] = position in `to` of the element at position i in `from`.
    let p: Vec<usize> = from
        .iter()
        .map(|value| {
            to.iter()
                .position(|x| x == value)
                .expect("from and to must contain the same elements")
        })
        .collect();
    let mut inversions = 0usize;
    for i in 0..p.len() {
        for j in (i + 1)..p.len() {
            if p[i] > p[j] {
                inversions += 1;
            }
        }
    }
    inversions % 2 == 1
}

/// Re-expresses a tetrahedral tag against a different neighbor ordering.
///
/// `stored` is `1` (`@`) or `2` (`@@`) defined relative to the `reference`
/// ordering of the four neighbor atom indices; the return value is the tag that
/// describes the *same* 3D arrangement relative to the `target` ordering.
/// `reference` and `target` must be permutations of each other.
pub fn tetrahedral_tag_for_order(stored: u8, reference: &[usize], target: &[usize]) -> u8 {
    if neighbor_permutation_is_odd(reference, target) {
        3 - stored
    } else {
        stored
    }
}

/// Whether a tag written against a three-coordinate centre's listed
/// neighbours changes parity when its lone pair moves from where SMILES puts
/// it to where the crate keeps it.
///
/// Neither Daylight nor OpenSMILES says where the lone pair of a centre such
/// as `[S@](=O)`, `[P@@H]` or three-bonded `[B@-]` stands in the neighbour
/// order. It is read in the slot an implicit hydrogen takes: right after the
/// from-atom, or first for an atom that starts the string; a bracket hydrogen
/// of the same atom follows it. That is the one rule the specifications have,
/// applied to the other unwritten ligand. It makes `[N@@](A)(B)C` the same
/// shape as `[C@@H](A)(B)C`, and `C[P@@H]C` the same as `C[P@@]([H])C`, which
/// a hydrogen read before the lone pair would not. The crate keeps the lone
/// pair last, which is an even permutation of that slot when there is a
/// from-atom, so only a centre written first changes: there RDKit's reading
/// of `[P@@H]` and three-bonded `[B@-]` and Open Babel's of `[S@](=O)` agree
/// with this rule, and the crate's earlier reading agreed with neither.
pub(crate) fn lone_pair_written_inverts(listed: usize, has_from: bool) -> bool {
    listed == 3 && !has_from
}

/// The four carriers of an allene centre, in the canonical reference ordering
/// its tag is stored against: the two ends sorted by atom index, and within
/// each end its substituents sorted by atom index.
///
/// An allene is chiral in the same way an sp3 centre is — the two ends are
/// held at right angles, so their four substituents sit at the corners of an
/// elongated tetrahedron — but the carriers are one atom further out than the
/// centre's own neighbours. A tag stored against the centre's two neighbours
/// cannot say which way four substituents wind, which is why this ordering
/// exists: it depends only on the atoms' identities, so it survives any
/// renumbering and can be recomputed at any point.
///
/// `None` when the centre is not a proper allene: it must have exactly two
/// neighbours carrying two substituents each.
pub fn index_sorted_allene_carriers<M: crate::molecule::base::MoleculeCore + ?Sized>(
    mol: &M,
    centre: usize,
) -> Option<[usize; 4]> {
    let mut ends: Vec<usize> = mol.atom_bonds()[centre]
        .iter()
        .map(|bond| bond.target())
        .collect();
    if ends.len() != 2 {
        return None;
    }
    ends.sort_unstable();

    let mut carriers = Vec::with_capacity(4);
    for &end in &ends {
        let mut substituents: Vec<usize> = mol.atom_bonds()[end]
            .iter()
            .map(|bond| bond.target())
            .filter(|&target| target != centre)
            .collect();
        substituents.sort_unstable();
        if substituents.len() != 2 {
            return None;
        }
        carriers.extend(substituents);
    }
    Some([carriers[0], carriers[1], carriers[2], carriers[3]])
}

/// The canonical reference ordering for a tetrahedral centre: its neighbor atom
/// indices sorted ascending. This ordering depends only on the identities of the
/// neighbors (not on bond insertion order), so a tag stored against it survives
/// any reordering of the centre's bond list and is trivial to update when the
/// atoms are relabeled.
pub fn index_sorted_neighbors<M: crate::molecule::base::MoleculeCore + ?Sized>(
    mol: &M,
    center: usize,
) -> Vec<usize> {
    let mut neighbors: Vec<usize> = mol.atom_bonds()[center]
        .iter()
        .map(|bond| bond.target())
        .collect();
    neighbors.sort_unstable();
    neighbors
}

/// Maps each SMILES `@OH1`..`@OH30` class to an octahedron vertex assignment.
///
/// `OH_VERTEX_TABLE[n - 1][i]` is the octahedron vertex occupied by the atom at
/// position `i` of the SMILES neighbor list. Vertex labels: 0 = +z, 1 = +x,
/// 2 = +y, 3 = -x, 4 = -y, 5 = -z, where OH1 places the neighbor list as
/// [+z, +x, +y, -x, -y, -z] (axis a-f, U shape, anticlockwise viewed from a).
/// Two assignments describe the same stereochemistry iff they differ by a
/// proper rotation of the octahedron (see [`OCT_ROTATIONS`]); the 30 rows are
/// exactly the 720/24 rotation cosets.
pub(crate) const OH_VERTEX_TABLE: [[u8; 6]; 30] = [
    [0, 1, 2, 3, 4, 5], // OH1
    [0, 1, 4, 3, 2, 5], // OH2
    [0, 1, 2, 3, 5, 4], // OH3
    [0, 1, 2, 4, 3, 5], // OH4
    [0, 1, 2, 4, 5, 3], // OH5
    [0, 1, 2, 5, 3, 4], // OH6
    [0, 1, 2, 5, 4, 3], // OH7
    [0, 1, 3, 2, 4, 5], // OH8
    [0, 1, 3, 2, 5, 4], // OH9
    [0, 1, 3, 4, 2, 5], // OH10
    [0, 1, 3, 4, 5, 2], // OH11
    [0, 1, 3, 5, 2, 4], // OH12
    [0, 1, 3, 5, 4, 2], // OH13
    [0, 1, 4, 2, 3, 5], // OH14
    [0, 1, 4, 2, 5, 3], // OH15
    [0, 1, 4, 3, 5, 2], // OH16
    [0, 1, 4, 5, 2, 3], // OH17
    [0, 1, 4, 5, 3, 2], // OH18
    [0, 1, 5, 2, 3, 4], // OH19
    [0, 1, 5, 2, 4, 3], // OH20
    [0, 1, 5, 3, 2, 4], // OH21
    [0, 1, 5, 3, 4, 2], // OH22
    [0, 1, 5, 4, 2, 3], // OH23
    [0, 1, 5, 4, 3, 2], // OH24
    [0, 5, 1, 2, 3, 4], // OH25
    [0, 5, 1, 2, 4, 3], // OH26
    [0, 5, 1, 3, 2, 4], // OH27
    [0, 5, 1, 3, 4, 2], // OH28
    [0, 5, 1, 4, 2, 3], // OH29
    [0, 5, 1, 4, 3, 2], // OH30
];

/// The 24 proper rotations of the octahedron as permutations of the vertex
/// labels used in [`OH_VERTEX_TABLE`] (`rot[v]` is the image of vertex `v`).
pub(crate) const OCT_ROTATIONS: [[u8; 6]; 24] = [
    [0, 1, 2, 3, 4, 5],
    [0, 2, 3, 4, 1, 5],
    [0, 3, 4, 1, 2, 5],
    [0, 4, 1, 2, 3, 5],
    [1, 0, 4, 5, 2, 3],
    [1, 2, 0, 4, 5, 3],
    [1, 4, 5, 2, 0, 3],
    [1, 5, 2, 0, 4, 3],
    [2, 0, 1, 5, 3, 4],
    [2, 1, 5, 3, 0, 4],
    [2, 3, 0, 1, 5, 4],
    [2, 5, 3, 0, 1, 4],
    [3, 0, 2, 5, 4, 1],
    [3, 2, 5, 4, 0, 1],
    [3, 4, 0, 2, 5, 1],
    [3, 5, 4, 0, 2, 1],
    [4, 0, 3, 5, 1, 2],
    [4, 1, 0, 3, 5, 2],
    [4, 3, 5, 1, 0, 2],
    [4, 5, 1, 0, 3, 2],
    [5, 1, 4, 3, 2, 0],
    [5, 2, 1, 4, 3, 0],
    [5, 3, 2, 1, 4, 0],
    [5, 4, 3, 2, 1, 0],
];

/// Computes the `@OH` class that expresses the same octahedral stereochemistry
/// after the SMILES neighbor listing order of the center changes.
///
/// `old_neighbors` and `new_neighbors` must contain the same 6 atom ids; each
/// gives the order in which the neighbors are listed around the center in the
/// old and new SMILES respectively. Returns `None` when the input is not a
/// valid OH class (1-30) or the neighbor lists are not a permutation of each
/// other with length 6.
pub fn remap_oh_number(config: u8, old_neighbors: &[usize], new_neighbors: &[usize]) -> Option<u8> {
    if !(1..=30).contains(&config) || old_neighbors.len() != 6 || new_neighbors.len() != 6 {
        return None;
    }
    let vmap = &OH_VERTEX_TABLE[(config - 1) as usize];

    // Vertex occupied by the atom at each position of the new listing
    let mut occupied = [0u8; 6];
    for (new_pos, atom) in new_neighbors.iter().enumerate() {
        let old_pos = old_neighbors.iter().position(|a| a == atom)?;
        occupied[new_pos] = vmap[old_pos];
    }

    // The new class is the unique row that matches up to a proper rotation
    for (idx, candidate) in OH_VERTEX_TABLE.iter().enumerate() {
        for rotation in &OCT_ROTATIONS {
            if (0..6).all(|pos| rotation[occupied[pos] as usize] == candidate[pos]) {
                return Some((idx + 1) as u8);
            }
        }
    }
    None
}

/// Trigonal-bipyramidal `@TB1`..`@TB20` vertex assignments and the descriptor's
/// symmetry group (D3, order 6), derived from RDKit. Analogous to
/// [`OH_VERTEX_TABLE`]/[`OCT_ROTATIONS`].
pub(crate) const TB_VERTEX_TABLE: [[u8; 5]; 20] = [
    [0, 1, 2, 3, 4],
    [0, 1, 3, 2, 4],
    [0, 1, 2, 4, 3],
    [0, 1, 3, 4, 2],
    [0, 1, 4, 2, 3],
    [0, 1, 4, 3, 2],
    [0, 4, 1, 2, 3],
    [0, 4, 1, 3, 2],
    [1, 0, 2, 3, 4],
    [1, 0, 2, 4, 3],
    [1, 0, 3, 2, 4],
    [1, 0, 3, 4, 2],
    [1, 0, 4, 2, 3],
    [1, 0, 4, 3, 2],
    [1, 2, 0, 3, 4],
    [1, 2, 0, 4, 3],
    [1, 2, 3, 0, 4],
    [1, 2, 3, 4, 0],
    [1, 2, 4, 0, 3],
    [1, 2, 4, 3, 0],
];
pub(crate) const TB_ROTATIONS: [[u8; 5]; 6] = [
    [0, 1, 2, 3, 4],
    [0, 2, 3, 1, 4],
    [0, 3, 1, 2, 4],
    [4, 1, 3, 2, 0],
    [4, 2, 1, 3, 0],
    [4, 3, 2, 1, 0],
];

/// Square-planar `@SP1`..`@SP3` vertex assignments and symmetry group (D4, order
/// 8), derived from RDKit.
pub(crate) const SP_VERTEX_TABLE: [[u8; 4]; 3] = [[0, 1, 2, 3], [0, 2, 1, 3], [0, 1, 3, 2]];
pub(crate) const SP_ROTATIONS: [[u8; 4]; 8] = [
    [0, 1, 2, 3],
    [0, 3, 2, 1],
    [1, 0, 3, 2],
    [1, 2, 3, 0],
    [2, 1, 0, 3],
    [2, 3, 0, 1],
    [3, 0, 1, 2],
    [3, 2, 1, 0],
];

/// Remaps a trigonal-bipyramidal `@TB` class when the neighbor listing order
/// changes from `old_neighbors` to `new_neighbors` (same coset-lookup scheme as
/// [`remap_oh_number`]).
pub fn remap_tb_number(config: u8, old_neighbors: &[usize], new_neighbors: &[usize]) -> Option<u8> {
    remap_stereo_class(
        config,
        old_neighbors,
        new_neighbors,
        &TB_VERTEX_TABLE,
        &TB_ROTATIONS,
    )
}

/// Remaps a square-planar `@SP` class when the neighbor listing order changes.
pub fn remap_sp_number(config: u8, old_neighbors: &[usize], new_neighbors: &[usize]) -> Option<u8> {
    remap_stereo_class(
        config,
        old_neighbors,
        new_neighbors,
        &SP_VERTEX_TABLE,
        &SP_ROTATIONS,
    )
}

/// Generic coset remap shared by TB and SP: `vertex_table[config-1]` gives the
/// vertex occupied by each listed neighbor; the new class is the row matching the
/// relisted occupancy up to a symmetry-group element.
fn remap_stereo_class<const N: usize>(
    config: u8,
    old_neighbors: &[usize],
    new_neighbors: &[usize],
    vertex_table: &[[u8; N]],
    rotations: &[[u8; N]],
) -> Option<u8> {
    let count = vertex_table.len() as u8;
    if config < 1 || config > count || old_neighbors.len() != N || new_neighbors.len() != N {
        return None;
    }
    let vmap = &vertex_table[(config - 1) as usize];

    let mut occupied = [0u8; N];
    for (new_pos, atom) in new_neighbors.iter().enumerate() {
        let old_pos = old_neighbors.iter().position(|a| a == atom)?;
        occupied[new_pos] = vmap[old_pos];
    }

    for (idx, candidate) in vertex_table.iter().enumerate() {
        for rotation in rotations {
            if (0..N).all(|pos| rotation[occupied[pos] as usize] == candidate[pos]) {
                return Some((idx + 1) as u8);
            }
        }
    }
    None
}

/// Represents the shape of an octahedral configuration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum OctahedralShape {
    U,    // U-shaped configuration
    Z,    // Z-shaped configuration
    Four, // 4-shaped configuration
    None,
}

/// Represents the winding direction of ligands in an octahedral configuration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum WindingDirection {
    Clockwise,
    Counterclockwise,
    None,
}

impl WindingDirection {
    pub fn reverse(&self) -> WindingDirection {
        match self {
            WindingDirection::Clockwise => WindingDirection::Counterclockwise,
            WindingDirection::Counterclockwise => WindingDirection::Clockwise,
            WindingDirection::None => WindingDirection::None,
        }
    }
}

/// Represents the direction of the viewing axis in an octahedral configuration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AxisDirection {
    AtoF,
    AtoE,
    AtoD,
    AtoC,
    AtoB,
    None,
}

/// Represents the orientation of the viewing axis in an octahedral configuration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AxisOrientation {
    Normal,
    Reversed,
    None,
}

impl ChiralClass {
    pub fn invert(&self) -> Self {
        match self {
            ChiralClass::Clockwise => ChiralClass::Counterclockwise,
            ChiralClass::Counterclockwise => ChiralClass::Clockwise,
            ChiralClass::CisTransCounterclockwise => ChiralClass::CisTransClockwise,
            ChiralClass::CisTransClockwise => ChiralClass::CisTransCounterclockwise,
            ChiralClass::TH(1) => ChiralClass::TH(2),
            ChiralClass::TH(2) => ChiralClass::TH(1),
            ChiralClass::AL(1) => ChiralClass::AL(2),
            ChiralClass::AL(2) => ChiralClass::AL(1),
            // TODO: Handle other chiral classes
            _ => *self,
        }
    }

    pub fn clockness(&self) -> ChiralClass {
        match self {
            ChiralClass::Clockwise | ChiralClass::Counterclockwise => *self,
            ChiralClass::CisTransClockwise => ChiralClass::Clockwise,
            ChiralClass::CisTransCounterclockwise => ChiralClass::Counterclockwise,
            ChiralClass::AL(1) => ChiralClass::Counterclockwise,
            ChiralClass::AL(2) => ChiralClass::Clockwise,
            ChiralClass::TH(1) => ChiralClass::Counterclockwise,
            ChiralClass::TH(2) => ChiralClass::Clockwise,
            _ => ChiralClass::None,
        }
    }
}

pub trait ChiralClassifier {
    fn identify_chiral_classes(&mut self);
    fn determine_cis_trans_chirality(
        &self,
        center_atom_index: usize,
        center_neighbors: &[BondTarget],
        chiral_classes: &mut [ChiralClass],
    ) -> ChiralClass;
    fn determine_square_planar_chirality(
        &self,
        index: usize,
        neighbors: &[BondTarget],
    ) -> ChiralClass;
    fn determine_allene_chirality(&self, neighbors: &[BondTarget]) -> Option<ChiralClass>;
    fn determine_trigonal_bipyramidal_chirality(
        &self,
        index: usize,
        neighbors: &[BondTarget],
    ) -> ChiralClass;
    #[expect(
        clippy::type_complexity,
        reason = "axial and equatorial pairs; naming the tuple would add a public type"
    )]
    fn identify_axial_equatorial(
        &self,
        vectors_and_indices: &[(Vector3D, usize)],
    ) -> (Vec<(usize, usize)>, Vec<(usize, usize)>);
    fn determine_octahedral_chirality(&self, index: usize, neighbors: &[BondTarget])
    -> ChiralClass;
    fn identify_octahedral_configuration(
        &self,
        vectors: &[(Vector3D, usize)],
    ) -> (
        (OctahedralShape, WindingDirection),
        (Vector3D, usize, usize),
    );
    fn determine_shape(
        &self,
        v1: &Vector3D,
        v2: &Vector3D,
        v3: &Vector3D,
        v4: &Vector3D,
        axis: &Vector3D,
    ) -> (OctahedralShape, WindingDirection);
    fn determine_tetrahedral_chirality(
        &self,
        index: usize,
        neighbors: &[BondTarget],
    ) -> ChiralClass;
    fn assign_oh_number(
        &self,
        shape: OctahedralShape,
        viewing_axis: &(Vector3D, usize, usize),
        winding: WindingDirection,
    ) -> u8;
    fn determine_axis_direction(
        &self,
        viewing_axis: &(Vector3D, usize, usize),
    ) -> (AxisDirection, AxisOrientation);
    fn find_opposite_pairs(
        &self,
        vectors: &[(Vector3D, usize)],
    ) -> Vec<((Vector3D, usize), (Vector3D, usize))>;
    fn is_potential_octahedral(&self, neighbors: &[BondTarget]) -> bool;
    fn is_potential_trigonal_bipyramidal(&self, neighbors: &[BondTarget]) -> bool;
    fn is_potential_tetrahedral_center(&self, atomic_number: u8, neighbors: &[BondTarget]) -> bool;
    fn is_tetrahedral_allene(&self, atomic_number: u8, neighbors: &[BondTarget]) -> bool;
    fn is_potential_cis_trans(&self, neighbors: &[BondTarget]) -> bool;
    fn calculate_plane(&self, center: usize, neighbors: &[BondTarget]) -> Option<Vector3D>;
    fn is_mol_chiral(&self) -> bool;
}

impl ChiralClassifier for MolecularGeometry {
    fn identify_chiral_classes(&mut self) {
        if self.chiral_classes.is_some() {
            return;
        }
        let mut chiral_classes = vec![ChiralClass::None; self.len()];

        for (index, &atomic_number) in self.atomic_numbers().iter().enumerate() {
            // If we already know the chirality, skip it
            if chiral_classes[index] != ChiralClass::None {
                continue;
            }
            let Some(neighbors) = self.get_atom_bonds(index) else {
                continue;
            };

            chiral_classes[index] = if self
                .is_potential_tetrahedral_center(atomic_number, neighbors)
            {
                let tetrahedral_chirality = self.determine_tetrahedral_chirality(index, neighbors);
                if tetrahedral_chirality != ChiralClass::None {
                    tetrahedral_chirality
                } else {
                    self.determine_square_planar_chirality(index, neighbors)
                }
            } else if self.is_tetrahedral_allene(atomic_number, neighbors) {
                self.determine_allene_chirality(neighbors)
                    .unwrap_or(ChiralClass::None)
            } else if self.is_potential_cis_trans(neighbors) {
                self.determine_cis_trans_chirality(index, neighbors, &mut chiral_classes)
            } else if self.is_potential_trigonal_bipyramidal(neighbors) {
                self.determine_trigonal_bipyramidal_chirality(index, neighbors)
            } else if self.is_potential_octahedral(neighbors) {
                self.determine_octahedral_chirality(index, neighbors)
            } else {
                ChiralClass::None
            };
        }

        self.chiral_classes = Some(chiral_classes);
    }

    /// Double bond geometry, read from coordinates and stored the way the
    /// SMILES side stores it.
    ///
    /// `convert_directional_bonds_to_chiral` fixes that convention: the
    /// reference substituent at each end is [`cis_trans_reference`]; the end with the lower atom index is
    /// always `CisTransCounterclockwise`, and the other end is
    /// `CisTransClockwise` when the two references are on opposite sides and
    /// `CisTransCounterclockwise` when they are on the same one.
    ///
    /// This used to build its own frame instead — a perpendicular axis from the
    /// centre's first neighbour, applied to both ends — which got three things
    /// wrong at once. It wrote the plain `Clockwise` and `Counterclockwise`
    /// classes, which are the tetrahedral ones, so `C/C=C/C` came back as
    /// `C[C@@H]=[C@@H]C`, with stereocentres invented on atoms that are not
    /// stereocentres. It shared one axis between two ends whose frames are
    /// mirror images. And it keyed on whichever neighbour the bond list
    /// happened to hold first at each end independently, so the answer moved
    /// with the order the bonds were built in.
    fn determine_cis_trans_chirality(
        &self,
        center_atom_index: usize,
        _center_neighbors: &[BondTarget],
        chiral_classes: &mut [ChiralClass],
    ) -> ChiralClass {
        // Every double bond is tried: a phosphorus with `P=S` and `P=C` is an
        // end of the second only, whichever is listed first. An atom holds
        // the geometry of one double bond, so a bond with an end that has two
        // geometric double bonds gets none, as in the SMILES reader.
        let geometric = |atom: usize| -> Vec<usize> {
            self.get_atom_bonds(atom)
                .unwrap_or_default()
                .iter()
                .filter(|bond| bond.bond_order() == BondOrder::Double)
                .map(|bond| bond.target())
                .filter(|&partner| {
                    let mut scratch = chiral_classes.to_vec();
                    cis_trans_class_across(self, atom, partner, &mut scratch) != ChiralClass::None
                })
                .collect()
        };
        match geometric(center_atom_index)[..] {
            [partner] if geometric(partner) == [center_atom_index] => {
                cis_trans_class_across(self, center_atom_index, partner, chiral_classes)
            }
            _ => ChiralClass::None,
        }
    }

    /// Determines the chirality of a square planar structure.
    ///
    /// # Arguments
    ///
    /// * `index` - The index of the central atom.
    /// * `neighbors` - A slice of `BondTarget` representing the neighboring atoms.
    ///
    /// # Returns
    ///
    /// A `ChiralClass` indicating the chirality of the square planar center.
    ///
    /// This geometric analysis allows us to classify the square planar structure into
    /// one of three chiral arrangements: U-shaped, Z-shaped, or 4-shaped.
    fn determine_square_planar_chirality(
        &self,
        index: usize,
        neighbors: &[BondTarget],
    ) -> ChiralClass {
        if neighbors.len() != 4 {
            return ChiralClass::None;
        }

        let self_position = match self.get_atom_position(index) {
            Some(pos) => pos,
            None => return ChiralClass::None,
        };

        let positions: Vec<Vector3D> = neighbors
            .iter()
            .flat_map(|&neighbor| self.get_atom_position(neighbor.target()))
            .collect();

        if positions.len() != 4 {
            return ChiralClass::None;
        }

        let vectors: Vec<Vector3D> = positions.iter().map(|&pos| pos - self_position).collect();

        let cross1: Vector3D = vectors[0].cross(&vectors[1]);
        let cross2: Vector3D = vectors[1].cross(&vectors[2]);
        let cross3: Vector3D = vectors[2].cross(&vectors[3]);
        let cross4: Vector3D = vectors[3].cross(&vectors[0]);

        // This is used for Z and 4
        let magnitude1 = cross1.magnitude();

        // Check if all cross products are pointing in the same direction
        let dot1 = cross1.dot(&cross2);
        let dot2 = cross2.dot(&cross3);
        let dot3 = cross3.dot(&cross4);
        let dot4 = cross4.dot(&cross1);

        match (dot1.abs(), dot2.abs(), dot3.abs(), dot4.abs()) {
            (0.1..=f64::MAX, 0.1..=f64::MAX, 0.1..=f64::MAX, 0.1..=f64::MAX) => ChiralClass::SP(1), // U
            (-0.1..=0.1, -0.1..=0.1, -0.1..=0.1, -0.1..=0.1) => {
                if magnitude1 > 0.1 {
                    ChiralClass::SP(3) // Z
                } else {
                    ChiralClass::SP(2) // 4
                }
            }
            _ => ChiralClass::None,
        }
    }

    /// Determines the chirality of a trigonal bipyramidal structure.  /// /// # Arguments ///
    /// * `index` - The index of the central atom.
    /// * `neighbors` - A slice of `BondTarget` representing the neighboring atoms.
    ///
    /// # Returns
    ///
    /// A `ChiralClass` indicating the chirality of the trigonal bipyramidal center.
    fn determine_trigonal_bipyramidal_chirality(
        &self,
        index: usize,
        neighbors: &[BondTarget],
    ) -> ChiralClass {
        if neighbors.len() != 5 {
            return ChiralClass::None;
        }

        let central_position = match self.get_atom_position(index) {
            Some(pos) => pos,
            None => return ChiralClass::None,
        };

        let neighbor_positions: Vec<(Vector3D, usize)> = neighbors
            .iter()
            .map(|&neighbor| {
                (
                    self.get_atom_position(neighbor.target()).unwrap(),
                    neighbor.target(),
                )
            })
            .collect();

        if neighbor_positions.len() != 5 {
            return ChiralClass::None;
        }

        let vectors_and_indices: Vec<(Vector3D, usize)> = neighbor_positions
            .iter()
            .map(|&(pos, index)| (pos - central_position, index))
            .collect();

        // Identify axial and equatorial ligands
        let (axial_indices, equatorial_indices) =
            self.identify_axial_equatorial(&vectors_and_indices);
        if axial_indices.len() != 2 || equatorial_indices.len() != 3 {
            return ChiralClass::None;
        }
        let is_ordered = axial_indices[0].1 < axial_indices[1].1;
        let axial_indices = [axial_indices[0].0, axial_indices[1].0];
        let equatorial_indices = [
            equatorial_indices[0],
            equatorial_indices[1],
            equatorial_indices[2],
        ];
        // Is ordering clockwise?
        let mut is_clockwise = equatorial_indices[0].1 < equatorial_indices[1].1
            && equatorial_indices[1].1 < equatorial_indices[2].1;
        if is_ordered {
            is_clockwise = !is_clockwise;
        }

        // Determine chirality based on the viewing axis and order
        match (&axial_indices, is_clockwise) {
            ([0, 4], false) => ChiralClass::TB(1), // a -> e, (b, c, d) anti-clockwise
            ([0, 4], true) => ChiralClass::TB(2),  // a -> e, (b, c, d) clockwise
            ([0, 3], false) => ChiralClass::TB(3), // a -> d, (b, c, e) anti-clockwise
            ([0, 3], true) => ChiralClass::TB(4),  // a -> d, (b, c, e) clockwise
            ([0, 2], false) => ChiralClass::TB(5), // a -> c, (b, d, e) anti-clockwise
            ([0, 2], true) => ChiralClass::TB(6),  // a -> c, (b, d, e) clockwise
            ([0, 1], false) => ChiralClass::TB(7), // a -> b, (c, d, e) anti-clockwise
            ([0, 1], true) => ChiralClass::TB(8),  // a -> b, (c, d, e) clockwise
            ([1, 4], false) => ChiralClass::TB(9), // b -> e, (a, c, d) anti-clockwise
            ([1, 4], true) => ChiralClass::TB(11), // b -> e, (a, c, d) clockwise
            ([1, 3], false) => ChiralClass::TB(10), // b -> d, (a, c, e) anti-clockwise
            ([1, 3], true) => ChiralClass::TB(12), // b -> d, (a, c, e) clockwise
            ([1, 2], false) => ChiralClass::TB(13), // b -> c, (a, d, e) anti-clockwise
            ([1, 2], true) => ChiralClass::TB(14), // b -> c, (a, d, e) clockwise
            ([2, 4], false) => ChiralClass::TB(15), // c -> e, (a, b, d) anti-clockwise
            ([2, 4], true) => ChiralClass::TB(20), // c -> e, (a, b, d) clockwise
            ([2, 3], false) => ChiralClass::TB(16), // c -> d, (a, b, e) anti-clockwise
            ([2, 3], true) => ChiralClass::TB(19), // c -> d, (a, b, e) clockwise
            ([3, 4], false) => ChiralClass::TB(17), // d -> e, (a, b, c) anti-clockwise
            ([3, 4], true) => ChiralClass::TB(18), // d -> e, (a, b, c) clockwise
            _ => ChiralClass::None,
        }
    }

    /// Identifies axial and equatorial ligands in a trigonal bipyramidal structure.
    ///
    /// # Arguments
    ///
    /// * `vectors` - A slice of `Vector` representing the vectors from the central atom to its neighbors.
    ///
    /// # Returns
    ///
    /// A tuple containing two vectors of indices:
    /// - The first vector contains indices of the two axial ligands.
    /// - The second vector contains indices of the three equatorial ligands.
    fn identify_axial_equatorial(
        &self,
        vectors_and_indices: &[(Vector3D, usize)],
    ) -> (Vec<(usize, usize)>, Vec<(usize, usize)>) {
        let mut axial_indices = Vec::new();
        let mut equatorial_indices = Vec::new();

        for (i, &v1) in vectors_and_indices.iter().enumerate() {
            for (j, &v2) in vectors_and_indices.iter().enumerate() {
                if i < j && v1.0.is_opposite(&v2.0, 0.1) {
                    // If two vectors are nearly opposite (180 degrees apart), they form the axis
                    axial_indices.push((i, vectors_and_indices[i].1));
                    axial_indices.push((j, vectors_and_indices[j].1));
                }
            }
        }
        for (i, &v1) in vectors_and_indices.iter().enumerate() {
            if !axial_indices.contains(&(i, v1.1)) {
                equatorial_indices.push((i, v1.1));
            }
        }

        (axial_indices, equatorial_indices)
    }

    /// Determines the chirality of an octahedral structure.
    ///
    /// # Arguments
    ///
    /// * `index` - The index of the central atom in the molecule.
    /// * `neighbors` - A slice of `BondTarget` representing the neighboring atoms (ligands).
    ///
    /// # Returns
    ///
    /// A `ChiralClass` indicating the chirality of the octahedral center:
    /// - `ChiralClass::OH(n)` where n is 1-30, representing different octahedral configurations
    /// - `ChiralClass::None` if not chiral or indeterminate
    ///
    /// # Algorithm
    ///
    /// 1. Checks if there are exactly 6 neighbors (ligands).
    /// 2. Retrieves the positions of the central atom and its neighbors.
    /// 3. Identifies the shape and viewing axis based on the ligand positions.
    /// 4. Determines the winding direction (clockwise or anticlockwise) of the relevant ligands.
    /// 5. Assigns the appropriate OH number based on the shape, axis, and winding direction.
    fn determine_octahedral_chirality(
        &self,
        index: usize,
        neighbors: &[BondTarget],
    ) -> ChiralClass {
        if neighbors.len() != 6 {
            return ChiralClass::None;
        }

        let central_position = match self.get_atom_position(index) {
            Some(pos) => pos,
            None => return ChiralClass::None,
        };

        let neighbor_positions: Vec<(Vector3D, usize)> = neighbors
            .iter()
            .filter_map(|&neighbor| {
                Some((
                    self.get_atom_position(neighbor.target())?,
                    neighbor.target(),
                ))
            })
            .collect();

        if neighbor_positions.len() != 6 {
            return ChiralClass::None;
        }

        let vectors: Vec<(Vector3D, usize)> = neighbor_positions
            .iter()
            .map(|&(pos, index)| (pos - central_position, index))
            .collect();

        // Six neighbours are an octahedron only when they form three opposite
        // pairs. A distorted or degenerate set -- coordinates read from a
        // damaged file, two ligands on one spot -- has fewer, and reading a
        // viewing axis off the first pair of none indexed an empty list.
        if self.find_opposite_pairs(&vectors).len() != 3 {
            return ChiralClass::None;
        }

        let ((shape, winding), viewing_axis) = self.identify_octahedral_configuration(&vectors);
        let oh_number = self.assign_oh_number(shape, &viewing_axis, winding);

        ChiralClass::OH(oh_number)
    }

    /// Identifies the octahedral configuration (shape, viewing axis, and relevant ligands).
    fn identify_octahedral_configuration(
        &self,
        vectors: &[(Vector3D, usize)],
    ) -> (
        (OctahedralShape, WindingDirection),
        (Vector3D, usize, usize),
    ) {
        let pairs = self.find_opposite_pairs(vectors);
        let mut viewing_axis = (pairs[0].0.0 - pairs[0].1.0, pairs[0].0.1, pairs[0].1.1);
        if vectors[viewing_axis.1].1 > vectors[viewing_axis.2].1 {
            viewing_axis = (pairs[0].0.0, pairs[0].1.1, pairs[0].0.1);
        }

        let relevant_ligands: Vec<Vector3D> = vectors
            .iter()
            .enumerate()
            .filter(|&(index, _v)| index != viewing_axis.1 && index != viewing_axis.2)
            .map(|(_, vector)| vector.0)
            .collect();

        let shape = self.determine_shape(
            &relevant_ligands[0],
            &relevant_ligands[1],
            &relevant_ligands[2],
            &relevant_ligands[3],
            &viewing_axis.0,
        );

        (shape, viewing_axis)
    }

    /// Determines the shape of the octahedral configuration.
    fn determine_shape(
        &self,
        v1: &Vector3D,
        v2: &Vector3D,
        v3: &Vector3D,
        v4: &Vector3D,
        axis: &Vector3D,
    ) -> (OctahedralShape, WindingDirection) {
        let cross_product1 = v1.cross(v2).dot(axis);
        let cross_product2 = v2.cross(v3).dot(axis);
        let cross_product3 = v3.cross(v4).dot(axis);
        match (cross_product1, cross_product2, cross_product3) {
            (f64::MIN..=-0.1, f64::MIN..=-0.1, f64::MIN..=-0.1) => {
                (OctahedralShape::U, WindingDirection::Counterclockwise)
            }
            (0.1..=f64::MAX, 0.1..=f64::MAX, 0.1..=f64::MAX) => {
                (OctahedralShape::U, WindingDirection::Clockwise)
            }
            (f64::MIN..=-0.1, -0.1..=0.1, 0.1..=f64::MAX) => {
                (OctahedralShape::Z, WindingDirection::Counterclockwise)
            }
            (0.1..=f64::MAX, -0.1..=0.1, f64::MIN..=-0.1) => {
                (OctahedralShape::Z, WindingDirection::Clockwise)
            }
            (-0.1..=0.1, f64::MIN..=-0.1, -0.1..=0.1) => {
                (OctahedralShape::Four, WindingDirection::Counterclockwise)
            }
            (-0.1..=0.1, 0.1..=f64::MAX, -0.1..=0.1) => {
                (OctahedralShape::Four, WindingDirection::Clockwise)
            }
            _ => (OctahedralShape::None, WindingDirection::None),
        }
    }

    /// Assigns the OH number based on shape, viewing axis, and winding direction.
    fn assign_oh_number(
        &self,
        shape: OctahedralShape,
        viewing_axis: &(Vector3D, usize, usize),
        winding: WindingDirection,
    ) -> u8 {
        let (axis_direction, axis_orientation) = self.determine_axis_direction(viewing_axis);
        let mut winding = winding;
        if axis_orientation == AxisOrientation::Reversed {
            winding = winding.reverse();
        }
        oh_number_from_config(shape, axis_direction, winding)
    }

    /// Determines the direction of the viewing axis.
    fn determine_axis_direction(
        &self,
        viewing_axis: &(Vector3D, usize, usize),
    ) -> (AxisDirection, AxisOrientation) {
        match (viewing_axis.1, viewing_axis.2) {
            (0, 5) => (AxisDirection::AtoF, AxisOrientation::Normal),
            (0, 4) => (AxisDirection::AtoE, AxisOrientation::Normal),
            (0, 3) => (AxisDirection::AtoD, AxisOrientation::Normal),
            (0, 2) => (AxisDirection::AtoC, AxisOrientation::Normal),
            (0, 1) => (AxisDirection::AtoB, AxisOrientation::Normal),
            (5, 0) => (AxisDirection::AtoF, AxisOrientation::Reversed),
            (4, 0) => (AxisDirection::AtoE, AxisOrientation::Reversed),
            (3, 0) => (AxisDirection::AtoD, AxisOrientation::Reversed),
            (2, 0) => (AxisDirection::AtoC, AxisOrientation::Reversed),
            (1, 0) => (AxisDirection::AtoB, AxisOrientation::Reversed),
            _ => (AxisDirection::None, AxisOrientation::None),
        }
    }

    /// Finds opposite pairs of ligands in an octahedral structure.
    ///
    /// # Arguments
    ///
    /// * `vectors` - A slice of `Vector` representing the vectors from the central atom to its neighbors.
    ///
    /// # Returns
    ///
    /// A vector of tuples, each containing a pair of opposite vectors.
    fn find_opposite_pairs(
        &self,
        vectors: &[(Vector3D, usize)],
    ) -> Vec<((Vector3D, usize), (Vector3D, usize))> {
        let mut pairs = Vec::new();
        let tolerance = 0.1; // Tolerance for considering vectors as opposite

        for i in 0..vectors.len() {
            for j in i + 1..vectors.len() {
                if vectors[i].0.is_opposite(&vectors[j].0, tolerance) {
                    pairs.push(((vectors[i].0, i), (vectors[j].0, j)));
                }
            }
        }

        pairs
    }

    /// Determines the chirality of a tetrahedral center.
    ///
    /// # Arguments
    ///
    /// * `index` - The index of the central atom.
    /// * `neighbors` - A slice of `BondTarget` representing the neighboring atoms.
    ///
    /// # Returns
    ///
    /// A `ChiralClass` indicating the chirality of the tetrahedral center.
    fn determine_tetrahedral_chirality(
        &self,
        index: usize,
        neighbors: &[BondTarget],
    ) -> ChiralClass {
        if neighbors.len() != 4 {
            return ChiralClass::None;
        }

        // The centre's own position is not part of the measure below, but a
        // centre without coordinates is a molecule with nothing to read.
        if self.get_atom_position(index).is_none() {
            return ChiralClass::None;
        }

        // Store the tag against the centre's index-sorted neighbor ordering (the
        // convention used everywhere else), independent of bond listing order.
        let mut sorted_neighbors: Vec<usize> = neighbors.iter().map(|n| n.target()).collect();
        sorted_neighbors.sort_unstable();

        let neighbor_positions: Vec<Vector3D> = sorted_neighbors
            .iter()
            .flat_map(|&target| self.get_atom_position(target))
            .collect();

        if neighbor_positions.len() != 4 {
            return ChiralClass::None;
        }

        // The signed volume of the tetrahedron the four neighbours make,
        // measured from the first of them rather than from the centre.
        //
        // Three vectors from the centre answer the same question wherever
        // the centre sits inside its neighbours, and the two differ then
        // only by a positive factor -- see
        // [`crate::molecule::embed::chirality::StereoCenter`], which
        // derives it. They part company on a distorted centre, where the
        // three-vector form leaves one neighbour out of the measurement
        // entirely and swings with the centre atom's own position: on a
        // strained steroid it read a squashed ring-fusion carbon as
        // confidently correct where RDKit read the mirror image. This form
        // goes to zero exactly when the four neighbours go coplanar, which
        // is when there is no handedness left to read.
        let edge = |index: usize| neighbor_positions[index] - neighbor_positions[0];
        let signed_volume = edge(1).dot(&edge(2).cross(&edge(3)));

        if signed_volume.abs() < f64::EPSILON {
            ChiralClass::None // Planar arrangement
        } else if signed_volume < 0.0 {
            // Matches this crate's documented `ChiralClass::TH` convention
            // (`TH(u8), // @ 1..=2  1 = anti-clockwise, 2 = clockwise`) and
            // the SMILES parser's `@@` -> `TH(2)` mapping
            // (`crate::io::smiles::assign_proper_chirality`); cross-checked
            // against RDKit's `AssignStereochemistryFrom3D` via
            // `tests/embed_oracle.py`.
            ChiralClass::TH(1) // Anti-clockwise (@)
        } else {
            ChiralClass::TH(2) // Clockwise (@@)
        }
    }

    /// Determines the chirality of an allene-like structure from terminal substituents.
    ///
    /// Assumes the central atom is already known to be part of an allene system.
    fn determine_allene_chirality(&self, neighbors: &[BondTarget]) -> Option<ChiralClass> {
        let [left, right] = neighbors else {
            return None;
        };

        let left_neighbors = self.get_atom_bonds(left.target())?;
        let right_neighbors = self.get_atom_bonds(right.target())?;

        if left_neighbors.len() != 2 || right_neighbors.len() != 2 {
            return None;
        }

        let left_plane = self.calculate_plane(left.target(), left_neighbors)?;
        let right_plane = self.calculate_plane(right.target(), right_neighbors)?;

        let angle = left_plane.angle_between(&right_plane);

        Some(if angle > Some(0.0) {
            ChiralClass::AL(1)
        } else {
            ChiralClass::AL(2)
        })
    }

    /// Calculates the normal vector of the plane formed by a central atom and its two neighbors.
    ///
    /// Returns `None` if `neighbors` does not contain exactly two atoms, if any position is missing,
    /// or if the vectors are collinear.
    fn calculate_plane(&self, center: usize, neighbors: &[BondTarget]) -> Option<Vector3D> {
        if neighbors.len() != 2 {
            return None;
        }

        let center_pos = self.get_atom_position(center)?;
        let pos1 = self.get_atom_position(neighbors[0].target())?;
        let pos2 = self.get_atom_position(neighbors[1].target())?;

        let vec1 = pos1 - center_pos;
        let vec2 = pos2 - center_pos;

        // Check if vectors are not parallel (cross product is not zero)
        let cross_product = vec1.cross(&vec2);
        if cross_product.length() < f64::EPSILON {
            return None;
        }

        Some(cross_product)
    }

    /// Determines if an atom is a tetrahedral allene.
    ///
    /// # Arguments
    ///
    /// * `atomic_number` - The atomic number of the central atom.
    /// * `neighbors` - A slice of `BondTarget` representing the neighboring atoms.
    ///
    /// # Returns
    ///
    /// * `bool` - True if the atom is a tetrahedral allene, false otherwise.
    ///
    /// # Details
    ///
    /// A tetrahedral allene is a carbon atom (atomic number 6) with exactly two carbon neighbors,
    /// both connected by double bonds.
    fn is_tetrahedral_allene(&self, atomic_number: u8, neighbors: &[BondTarget]) -> bool {
        atomic_number == 6 // Is atom carbon
            && neighbors.len() == 2 // Does it have two neighbors
            && neighbors
                    .iter()
                    .all(|neighbor|
                        self.get_atomic_number(neighbor.target()) == 6 // Are all neighbors carbon
                        && neighbor.bond_order() == BondOrder::Double  // Are all bonds double
                                                                       // bonds
                        )
    }

    /// Determines if an atom is a potential trigonal bipyramidal center.
    ///
    /// # Arguments
    ///
    /// * `neighbors` - A slice of `BondTarget` representing the neighboring atoms.
    ///
    /// # Returns
    ///
    /// * `bool` - True if the atom has exactly 5 neighbors, indicating a potential trigonal bipyramidal structure.
    fn is_potential_trigonal_bipyramidal(&self, neighbors: &[BondTarget]) -> bool {
        neighbors.len() == 5
    }

    fn is_potential_cis_trans(&self, neighbors: &[BondTarget]) -> bool {
        // One double bond and one or two single ones: a carbon, or a nitrogen
        // whose lone pair takes the second position. Asking for two single
        // bonds turned away both ends of an azo `N=N`, so its geometry was
        // never read; an imine kept its own only because the carbon end
        // passed. `determine_cis_trans_chirality` already takes either.
        //
        // A second double bond does not disqualify an end: the phosphorus of
        // `C/C=P(/C)=O` and of `C/C=[P+](/C)[O-]` is one atom, and how its
        // oxide is written is a spelling. An end needs a single-bonded
        // substituent to place, which also excludes an allene's centre.
        (2..=3).contains(&neighbors.len())
            && neighbors
                .iter()
                .any(|neighbor| neighbor.bond_order() == BondOrder::Double)
            && neighbors
                .iter()
                .any(|neighbor| neighbor.bond_order() == BondOrder::Single)
            && neighbors.iter().all(|neighbor| {
                matches!(neighbor.bond_order(), BondOrder::Single | BondOrder::Double)
            })
    }

    /// Determines if an atom is a potential octahedral center.
    ///
    /// # Arguments
    ///
    /// * `neighbors` - A slice of `BondTarget` representing the neighboring atoms.
    ///
    /// # Returns
    ///
    /// * `bool` - True if the atom has exactly 6 neighbors, indicating a potential octahedral structure.
    fn is_potential_octahedral(&self, neighbors: &[BondTarget]) -> bool {
        neighbors.len() == 6
    }

    fn is_potential_tetrahedral_center(&self, atomic_number: u8, neighbors: &[BondTarget]) -> bool {
        let number_of_hydrogens = neighbors
            .iter()
            .filter(|&neighbor| self.get_atomic_number(neighbor.target()) == 1)
            .count();

        neighbors.len() == 4
            && number_of_hydrogens < 2
            && atomic_number != 16 // Sulfur
            && atomic_number != 34 // Selenium
    }

    fn is_mol_chiral(&self) -> bool {
        self.chiral_classes()
            .unwrap_or_default()
            .iter()
            .any(|&class| class != ChiralClass::None)
    }
}

/// Updates the chirality of a molecule in-place based on a given relabeling of atoms.
///
/// # Arguments
/// * `chiral_classes` - The array of chiral classes to update
/// * `mol` - The molecule whose chirality needs to be updated
/// * `labeling` - The new ordering of atoms (e.g., `[1,2,0]` means atom 0 moves to position 1)
///
/// # Examples
/// ```
/// use oxidane::prelude::*;
/// use oxidane::molecule::chirality::{ChiralClass, update_chirality_after_relabeling_in_place};
///
/// // Test tetrahedral chirality
/// let mut mol = MolecularGraph::from_smiles_single("N[C@](Br)(O)C").unwrap();
/// let labeling = vec![2, 1, 0]; // Swap first two atoms
/// update_chirality_after_relabeling_in_place(&mut mol, &labeling);
///
/// assert_eq!(mol.chiral_classes().unwrap()[1], ChiralClass::TH(2)); // Chirality inverted
///
/// // Trigonal bipyramidal centers keep a valid TB class after relabeling
/// let mut mol = MolecularGraph::from_smiles_single("S[As@TB1](F)(Cl)(Br)N").unwrap();
/// let labeling = vec![2, 1, 0];
/// update_chirality_after_relabeling_in_place(&mut mol, &labeling);
/// assert!(matches!(mol.chiral_classes().unwrap()[1], ChiralClass::TB(_)));
/// ```
pub fn update_chirality_after_relabeling_in_place(mol: &mut impl Molecule, labeling: &[usize]) {
    let mut temp_classes = vec![ChiralClass::None; mol.len()];
    let Some(chiral_classes) = mol.chiral_classes() else {
        return;
    };

    for (old_idx, &chiral_class) in chiral_classes.iter().enumerate() {
        let new_idx = *labeling.get(old_idx).unwrap_or(&old_idx);

        temp_classes[new_idx] = match chiral_class {
            ChiralClass::None => ChiralClass::None,
            // TODO: Implement cis/trans chirality
            ChiralClass::CisTransClockwise => ChiralClass::CisTransClockwise,
            ChiralClass::CisTransCounterclockwise => ChiralClass::CisTransCounterclockwise,
            ChiralClass::TH(n) => {
                let Some(neighbors) = mol.get_atom_bonds(old_idx) else {
                    continue;
                };
                if neighbors.len() != 4 {
                    continue;
                };
                let old_order: Vec<_> = neighbors.iter().map(|b| b.target()).collect();
                let new_order: Vec<_> = neighbors
                    .iter()
                    .map(|b| *labeling.get(b.target()).unwrap_or(&b.target()))
                    .collect();

                if calculate_permutation_parity(&old_order, &new_order) {
                    ChiralClass::TH(3 - n) // Swap 1<->2 to invert chirality
                } else {
                    ChiralClass::TH(n)
                }
            }

            ChiralClass::AL(n) => {
                let Some(neighbors) = mol.get_atom_bonds(old_idx) else {
                    continue;
                };
                if neighbors.len() != 2 {
                    continue;
                };
                let left = neighbors[0].target();
                let right = neighbors[1].target();
                // The carriers are the four substituents at the two ends. The
                // bond back to the centre must be left out: including it put
                // the centre in the list twice, and a permutation parity over
                // a list with a repeated element is not defined — which is
                // why an allene's tag did not survive renumbering against any
                // fixed reading of its carriers.
                let carriers: Vec<usize> = [left, right]
                    .iter()
                    .flat_map(|&end| {
                        mol.get_atom_bonds(end)
                            .unwrap_or_default()
                            .iter()
                            .map(|bond| bond.target())
                            .filter(|&target| target != old_idx)
                            .collect::<Vec<_>>()
                    })
                    .collect();
                if carriers.len() != 4 {
                    continue;
                }

                let old_order: Vec<_> = carriers.clone();
                let new_order: Vec<_> = carriers
                    .iter()
                    .map(|&target| *labeling.get(target).unwrap_or(&target))
                    .collect();

                if calculate_permutation_parity(&old_order, &new_order) {
                    ChiralClass::AL(3 - n) // Swap 1<->2 to invert chirality
                } else {
                    ChiralClass::AL(n)
                }
            }

            ChiralClass::SP(n) => {
                let Some(neighbors) = mol.get_atom_bonds(old_idx) else {
                    continue;
                };
                if neighbors.len() != 4 {
                    continue;
                };

                let old_order: Vec<_> = neighbors.iter().map(|b| b.target()).collect();
                let new_order: Vec<_> = neighbors
                    .iter()
                    .map(|b| *labeling.get(b.target()).unwrap_or(&b.target()))
                    .collect();

                update_sp_chirality(n, &old_order, &new_order)
            }

            ChiralClass::TB(n) => {
                let Some(neighbors) = mol.get_atom_bonds(old_idx) else {
                    continue;
                };
                if neighbors.len() != 5 {
                    continue;
                };

                let old_order: Vec<_> = neighbors.iter().map(|b| b.target()).collect();
                let new_order: Vec<_> = neighbors
                    .iter()
                    .map(|b| *labeling.get(b.target()).unwrap_or(&b.target()))
                    .collect();

                update_tb_chirality(n, &old_order, &new_order)
            }

            ChiralClass::OH(n) => {
                let Some(neighbors) = mol.get_atom_bonds(old_idx) else {
                    continue;
                };
                if neighbors.len() != 6 {
                    continue;
                };

                let old_order: Vec<_> = neighbors.iter().map(|b| b.target()).collect();
                let new_order: Vec<_> = neighbors
                    .iter()
                    .map(|b| *labeling.get(b.target()).unwrap_or(&b.target()))
                    .collect();

                update_oh_chirality(n, &old_order, &new_order)
            }

            ChiralClass::Clockwise | ChiralClass::Counterclockwise => {
                let Some(neighbors) = mol.get_atom_bonds(old_idx) else {
                    continue;
                };

                let number_of_double_bonds = neighbors
                    .iter()
                    .filter(|bond| bond.bond_order() == BondOrder::Double)
                    .count();
                let number_of_bonds = neighbors.len();

                let old_order: Vec<usize>;
                let new_order: Vec<usize>;

                if number_of_double_bonds == 2 && number_of_bonds == 2 {
                    // Allene-like structure
                    let left = neighbors[0].target();
                    let right = neighbors[1].target();
                    let left_neighbors = mol.get_atom_bonds(left).unwrap();
                    let right_neighbors = mol.get_atom_bonds(right).unwrap();
                    let combined_neighbors = [left_neighbors, right_neighbors].concat();

                    old_order = combined_neighbors
                        .iter()
                        .map(|b| b.target())
                        .filter(|&target| target != old_idx)
                        .collect();
                    new_order = combined_neighbors
                        .iter()
                        .map(|b| *labeling.get(b.target()).unwrap_or(&b.target()))
                        .filter(|&target| target != old_idx)
                        .collect();
                } else if number_of_double_bonds == 1 && number_of_bonds == 3 {
                    // Cis/trans double bond
                    if mol.number_of_bonded_element(old_idx, 1) == 1 {
                        // Handle case with hydrogen
                        let non_hydrogen_neighbor = neighbors
                            .iter()
                            .find(|bond| {
                                mol.get_atomic_number(bond.target()) != 1
                                    && bond.bond_order() == BondOrder::Single
                            })
                            .unwrap()
                            .target();
                        old_order = [non_hydrogen_neighbor, old_idx].to_vec();
                        new_order = [
                            *labeling
                                .get(non_hydrogen_neighbor)
                                .unwrap_or(&non_hydrogen_neighbor),
                            labeling[old_idx],
                        ]
                        .to_vec();
                    } else {
                        old_order = neighbors.iter().map(|b| b.target()).collect();
                        new_order = neighbors
                            .iter()
                            .map(|b| *labeling.get(b.target()).unwrap_or(&b.target()))
                            .collect();
                    }
                } else {
                    old_order = neighbors.iter().map(|b| b.target()).collect();
                    new_order = neighbors
                        .iter()
                        .map(|b| *labeling.get(b.target()).unwrap_or(&b.target()))
                        .collect();
                }

                if calculate_permutation_parity(&old_order, &new_order) {
                    match chiral_class {
                        ChiralClass::Clockwise => ChiralClass::Counterclockwise,
                        ChiralClass::Counterclockwise => ChiralClass::Clockwise,
                        _ => unreachable!(),
                    }
                } else {
                    chiral_class
                }
            }
        };
    }

    let chiral_classes = mol.chiral_classes_mut().unwrap();
    chiral_classes.copy_from_slice(&temp_classes);
}

/// Calculates whether a permutation has odd or even parity
fn calculate_permutation_parity(original: &[usize], permuted: &[usize]) -> bool {
    let mut inversions = 0;
    let n = original.len();

    // Create mapping from original values to their positions
    let mut pos_map = vec![0; original.iter().max().map_or(0, |&x| x + 1)];
    for (i, &val) in original.iter().enumerate() {
        pos_map[val] = i;
    }

    // Convert permuted sequence to positions in original
    let permuted_positions: Vec<_> = permuted.iter().map(|&x| pos_map[x]).collect();

    for i in 0..n {
        for j in (i + 1)..n {
            if permuted_positions[i] > permuted_positions[j] {
                inversions += 1;
            }
        }
    }

    inversions % 2 == 1
}

/// The neighbors of a relabelled centre in the order its SMILES lists them:
/// ascending new label. `old_order` holds the neighbor atom ids in their
/// original listing order and `new_order` the new label of each of those
/// neighbors, position for position.
fn relisted(old_order: &[usize], new_order: &[usize]) -> Vec<usize> {
    let mut positions: Vec<usize> = (0..old_order.len()).collect();
    positions.sort_by_key(|&i| new_order[i]);
    positions.iter().map(|&i| old_order[i]).collect()
}

/// Updates the chirality number for a trigonal-bipyramidal centre whose
/// neighbors have been relabelled; see [`relisted`] for the two orders.
fn update_tb_chirality(n: u8, old_order: &[usize], new_order: &[usize]) -> ChiralClass {
    ChiralClass::TB(remap_tb_number(n, old_order, &relisted(old_order, new_order)).unwrap_or(n))
}

/// Updates the chirality number for a square-planar centre whose neighbors
/// have been relabelled; see [`relisted`] for the two orders.
fn update_sp_chirality(n: u8, old_order: &[usize], new_order: &[usize]) -> ChiralClass {
    ChiralClass::SP(remap_sp_number(n, old_order, &relisted(old_order, new_order)).unwrap_or(n))
}

/// Updates the chirality number for an octahedral centre whose neighbors have
/// been relabelled; see [`relisted`] for the two orders.
fn update_oh_chirality(n: u8, old_order: &[usize], new_order: &[usize]) -> ChiralClass {
    ChiralClass::OH(remap_oh_number(n, old_order, &relisted(old_order, new_order)).unwrap_or(n))
}

/// Converts octahedral configuration parameters into the corresponding OH number (1-30).
///
/// # Arguments
///
/// * `shape` - The shape of the octahedral configuration (U, Z, or Four)
/// * `axis_direction` - The direction of the viewing axis
/// * `winding` - The winding direction (clockwise or counterclockwise)
///
/// # Returns
///
/// A number between 1 and 30 representing the specific octahedral configuration,
/// or 0 if the configuration is invalid.
pub fn oh_number_from_config(
    shape: OctahedralShape,
    axis_direction: AxisDirection,
    winding: WindingDirection,
) -> u8 {
    match (shape, axis_direction, winding) {
        (OctahedralShape::U, AxisDirection::AtoF, WindingDirection::Counterclockwise) => 1,
        (OctahedralShape::U, AxisDirection::AtoF, WindingDirection::Clockwise) => 2,
        (OctahedralShape::U, AxisDirection::AtoE, WindingDirection::Counterclockwise) => 3,
        (OctahedralShape::U, AxisDirection::AtoE, WindingDirection::Clockwise) => 16,
        (OctahedralShape::U, AxisDirection::AtoD, WindingDirection::Counterclockwise) => 6,
        (OctahedralShape::U, AxisDirection::AtoD, WindingDirection::Clockwise) => 18,
        (OctahedralShape::U, AxisDirection::AtoC, WindingDirection::Counterclockwise) => 19,
        (OctahedralShape::U, AxisDirection::AtoC, WindingDirection::Clockwise) => 24,
        (OctahedralShape::U, AxisDirection::AtoB, WindingDirection::Counterclockwise) => 25,
        (OctahedralShape::U, AxisDirection::AtoB, WindingDirection::Clockwise) => 30,
        (OctahedralShape::Z, AxisDirection::AtoF, WindingDirection::Counterclockwise) => 4,
        (OctahedralShape::Z, AxisDirection::AtoF, WindingDirection::Clockwise) => 14,
        (OctahedralShape::Z, AxisDirection::AtoE, WindingDirection::Counterclockwise) => 5,
        (OctahedralShape::Z, AxisDirection::AtoE, WindingDirection::Clockwise) => 15,
        (OctahedralShape::Z, AxisDirection::AtoD, WindingDirection::Counterclockwise) => 7,
        (OctahedralShape::Z, AxisDirection::AtoD, WindingDirection::Clockwise) => 17,
        (OctahedralShape::Z, AxisDirection::AtoC, WindingDirection::Counterclockwise) => 20,
        (OctahedralShape::Z, AxisDirection::AtoC, WindingDirection::Clockwise) => 23,
        (OctahedralShape::Z, AxisDirection::AtoB, WindingDirection::Counterclockwise) => 26,
        (OctahedralShape::Z, AxisDirection::AtoB, WindingDirection::Clockwise) => 29,
        (OctahedralShape::Four, AxisDirection::AtoF, WindingDirection::Counterclockwise) => 10,
        (OctahedralShape::Four, AxisDirection::AtoF, WindingDirection::Clockwise) => 8,
        (OctahedralShape::Four, AxisDirection::AtoE, WindingDirection::Counterclockwise) => 11,
        (OctahedralShape::Four, AxisDirection::AtoE, WindingDirection::Clockwise) => 9,
        (OctahedralShape::Four, AxisDirection::AtoD, WindingDirection::Counterclockwise) => 13,
        (OctahedralShape::Four, AxisDirection::AtoD, WindingDirection::Clockwise) => 12,
        (OctahedralShape::Four, AxisDirection::AtoC, WindingDirection::Counterclockwise) => 22,
        (OctahedralShape::Four, AxisDirection::AtoC, WindingDirection::Clockwise) => 21,
        (OctahedralShape::Four, AxisDirection::AtoB, WindingDirection::Counterclockwise) => 28,
        (OctahedralShape::Four, AxisDirection::AtoB, WindingDirection::Clockwise) => 27,
        _ => 0,
    }
}

/// Converts an OH number (1-30) into the corresponding octahedral configuration parameters.
///
/// # Arguments
///
/// * `oh_number` - A number between 1 and 30 representing a specific octahedral configuration
///
/// # Returns
///
/// A tuple containing the shape, axis direction, and winding direction for the given OH number,
/// or (None, None, None) if the number is invalid.
pub fn oh_config_from_number(oh_number: u8) -> (OctahedralShape, AxisDirection, WindingDirection) {
    match oh_number {
        1 => (
            OctahedralShape::U,
            AxisDirection::AtoF,
            WindingDirection::Counterclockwise,
        ),
        2 => (
            OctahedralShape::U,
            AxisDirection::AtoF,
            WindingDirection::Clockwise,
        ),
        3 => (
            OctahedralShape::U,
            AxisDirection::AtoE,
            WindingDirection::Counterclockwise,
        ),
        4 => (
            OctahedralShape::Z,
            AxisDirection::AtoF,
            WindingDirection::Counterclockwise,
        ),
        5 => (
            OctahedralShape::Z,
            AxisDirection::AtoE,
            WindingDirection::Counterclockwise,
        ),
        6 => (
            OctahedralShape::U,
            AxisDirection::AtoD,
            WindingDirection::Counterclockwise,
        ),
        7 => (
            OctahedralShape::Z,
            AxisDirection::AtoD,
            WindingDirection::Counterclockwise,
        ),
        8 => (
            OctahedralShape::Four,
            AxisDirection::AtoF,
            WindingDirection::Clockwise,
        ),
        9 => (
            OctahedralShape::Four,
            AxisDirection::AtoE,
            WindingDirection::Clockwise,
        ),
        10 => (
            OctahedralShape::Four,
            AxisDirection::AtoF,
            WindingDirection::Counterclockwise,
        ),
        11 => (
            OctahedralShape::Four,
            AxisDirection::AtoE,
            WindingDirection::Counterclockwise,
        ),
        12 => (
            OctahedralShape::Four,
            AxisDirection::AtoD,
            WindingDirection::Clockwise,
        ),
        13 => (
            OctahedralShape::Four,
            AxisDirection::AtoD,
            WindingDirection::Counterclockwise,
        ),
        14 => (
            OctahedralShape::Z,
            AxisDirection::AtoF,
            WindingDirection::Clockwise,
        ),
        15 => (
            OctahedralShape::Z,
            AxisDirection::AtoE,
            WindingDirection::Clockwise,
        ),
        16 => (
            OctahedralShape::U,
            AxisDirection::AtoE,
            WindingDirection::Clockwise,
        ),
        17 => (
            OctahedralShape::Z,
            AxisDirection::AtoD,
            WindingDirection::Clockwise,
        ),
        18 => (
            OctahedralShape::U,
            AxisDirection::AtoD,
            WindingDirection::Clockwise,
        ),
        19 => (
            OctahedralShape::U,
            AxisDirection::AtoC,
            WindingDirection::Counterclockwise,
        ),
        20 => (
            OctahedralShape::Z,
            AxisDirection::AtoC,
            WindingDirection::Counterclockwise,
        ),
        21 => (
            OctahedralShape::Four,
            AxisDirection::AtoC,
            WindingDirection::Clockwise,
        ),
        22 => (
            OctahedralShape::Four,
            AxisDirection::AtoC,
            WindingDirection::Counterclockwise,
        ),
        23 => (
            OctahedralShape::Z,
            AxisDirection::AtoC,
            WindingDirection::Clockwise,
        ),
        24 => (
            OctahedralShape::U,
            AxisDirection::AtoC,
            WindingDirection::Clockwise,
        ),
        25 => (
            OctahedralShape::U,
            AxisDirection::AtoB,
            WindingDirection::Counterclockwise,
        ),
        26 => (
            OctahedralShape::Z,
            AxisDirection::AtoB,
            WindingDirection::Counterclockwise,
        ),
        27 => (
            OctahedralShape::Four,
            AxisDirection::AtoB,
            WindingDirection::Clockwise,
        ),
        28 => (
            OctahedralShape::Four,
            AxisDirection::AtoB,
            WindingDirection::Counterclockwise,
        ),
        29 => (
            OctahedralShape::Z,
            AxisDirection::AtoB,
            WindingDirection::Clockwise,
        ),
        30 => (
            OctahedralShape::U,
            AxisDirection::AtoB,
            WindingDirection::Clockwise,
        ),
        _ => (
            OctahedralShape::None,
            AxisDirection::None,
            WindingDirection::None,
        ),
    }
}

/// The class of `center_atom_index` as an end of its double bond to
/// `partner`, read from coordinates; sets both ends in `chiral_classes`.
/// `ChiralClass::None` when that bond has no geometry.
fn cis_trans_class_across(
    molecule: &MolecularGeometry,
    center_atom_index: usize,
    partner: usize,
    chiral_classes: &mut [ChiralClass],
) -> ChiralClass {
    // Keyed on the pair, not on which end we were called with, so both
    // calls agree.
    let (first, second) = (
        center_atom_index.min(partner),
        center_atom_index.max(partner),
    );

    let reference = |atom: usize, partner: usize| -> Option<usize> {
        cis_trans_reference(molecule.get_atom_bonds(atom)?, partner)
    };
    let (Some(reference_first), Some(reference_second)) =
        (reference(first, second), reference(second, first))
    else {
        return ChiralClass::None;
    };

    // One or two substituents at each end. Two is the carbon case. One is
    // the imine case — a `C=N` whose nitrogen carries a lone pair in the
    // second position — and it is every bit as stereogenic; requiring two
    // threw away the configuration of every oxime and hydrazone in the
    // corpus. Three or more is not a double bond geometry at all.
    let ends_are_stereogenic = [(first, second), (second, first)]
        .iter()
        .all(|&(atom, exclude)| {
            molecule.get_atom_bonds(atom).is_some_and(|bonds| {
                (1..=2).contains(&cis_trans_substituents(bonds, exclude).count())
            })
        });
    if !ends_are_stereogenic {
        return ChiralClass::None;
    }

    let (Some(position_first), Some(position_second)) = (
        molecule.get_atom_position(first),
        molecule.get_atom_position(second),
    ) else {
        return ChiralClass::None;
    };
    let (Some(position_reference_first), Some(position_reference_second)) = (
        molecule.get_atom_position(reference_first),
        molecule.get_atom_position(reference_second),
    ) else {
        return ChiralClass::None;
    };

    // Which side of the double bond each reference sits on, as the
    // component of its bond perpendicular to the axis. Same sign is cis.
    let axis = position_second - position_first;
    let axis_length_squared = axis.dot(&axis);
    if axis_length_squared < f64::EPSILON {
        return ChiralClass::None;
    }
    let perpendicular = |from: Vector3D, to: Vector3D| -> Vector3D {
        let along = to - from;
        along - axis * (along.dot(&axis) / axis_length_squared)
    };
    let side_first = perpendicular(position_first, position_reference_first);
    let side_second = perpendicular(position_second, position_reference_second);
    let alignment = side_first.dot(&side_second);
    if alignment.abs() < 1e-9 {
        return ChiralClass::None; // collinear: no geometry to read
    }

    chiral_classes[first] = ChiralClass::CisTransCounterclockwise;
    chiral_classes[second] = if alignment < 0.0 {
        ChiralClass::CisTransClockwise
    } else {
        ChiralClass::CisTransCounterclockwise
    };
    chiral_classes[center_atom_index]
}
