use crate::graph_algorithms::monomorphism::Monomorphism;
use crate::graph_algorithms::ungraph::{NodeIndex, UnGraph};
use crate::int_map::IntMap;
use crate::molecule::base::MoleculeCore;
use crate::molecule::bond::BondOrder;
use crate::molecule::chirality::ChiralType;
use rustc_hash::FxHashMap;
use std::hash::{Hash, Hasher};

#[derive(Debug, Clone, Ord, PartialOrd, PartialEq, Eq, Hash)]
pub struct AtomInvariant {
    atomic_number: u8,
    charge: i8,
    aromaticity: bool,
    isotope: u16,
    chirality: ChiralType,
    implicit_hydrogen_count: u8,
    heavy_atom_bond_count: u8,
    /// The isotopes of the atom's hydrogens, descending, `0` where there are
    /// fewer than four of them.
    ///
    /// Hydrogens are not vertices of the canonization graph, so a deuterium is
    /// invisible to it and `[2H]CCCCC` and `CCCCC[2H]` -- the same molecule --
    /// canonicalized to different strings, the label staying wherever the input
    /// happened to put it. Counting the hydrogens is not enough to tell the two
    /// ends apart; their isotopes are what differs. Sorted, so the answer does
    /// not depend on the order the bonds are stored in.
    hydrogen_isotopes: [u16; 4],
    /// A stereocentre's tag, read against an ordering the graph itself fixes:
    /// its neighbours sorted by the orbit they fall in under the molecule's own
    /// automorphisms. `0` on an atom that is not a stereocentre, and on one
    /// whose neighbours the orbits cannot tell apart.
    ///
    /// A canonical labelling is unique only up to those automorphisms, and a
    /// tag is not part of the graph nauty sees -- so when a molecule carries
    /// several copies of the same arm, which copy lands at which canonical
    /// position is undetermined, and the tags come out in whatever order the
    /// input happened to hold. Reading each tag against an orbit ordering gives
    /// a number that is the same for every way of writing the molecule, so
    /// colouring by it tells the arms apart and removes the choice. Filled in
    /// by a second canonization pass; zero on the first, where no orbits are
    /// known yet.
    stereo_parity: u8,
    /// The atom's unpaired electrons.
    ///
    /// A radical is a property of the atom that the writer emits and the graph
    /// otherwise cannot see: a carbene `[CH]` in a ring and an ordinary ring
    /// `CH` have the same element, degree, charge and hydrogen count, so
    /// nothing else here tells them apart. Leaving it out let a molecule
    /// carrying one claim symmetries it does not have -- an imidazolylidene
    /// cage answered to its own imidazolium ring -- and which position the
    /// electron came out on was then decided by the input's atom order rather
    /// than by the molecule.
    radical_state: u8,
    /// How many dative bonds the atom accepts. The canonization graph labels
    /// a dative bond the same whichever end it is read from, so the arrow's
    /// direction is told by its ends: `[NH3]->[BH3]` and `[NH3]<-[BH3]` are
    /// different molecules. Zero, and so no change to any ordering, on a
    /// molecule without dative bonds.
    dative_bonds_accepted: u8,
    /// The atom's class, as in `[CH3:1]`, where the caller asks for classes to
    /// count; zero otherwise. Classes are no part of the molecule, so the
    /// ordinary canonical form ignores them. An atom-mapped writing still
    /// needs them to decide between atoms the graph alone cannot tell apart,
    /// the two methyls of `[CH3:1]C([CH3:2])O`. Last, so a zero here leaves
    /// every ordering the other fields make unchanged.
    atom_class: u32,
}

impl AtomInvariant {
    /// Records the atom's class for a pass that is to tell classes apart.
    pub(crate) fn set_atom_class(&mut self, class: u32) {
        self.atom_class = class;
    }

    /// Records the orbit-relative tag of a stereocentre for a further pass.
    pub(crate) fn set_stereo_parity(&mut self, parity: u8) {
        self.stereo_parity = parity;
    }

    #[allow(clippy::too_many_arguments)]
    fn new(
        atomic_number: u8,
        charge: i8,
        aromaticity: bool,
        isotope: u16,
        chirality: ChiralType,
        implicit_hydrogen_count: u8,
        heavy_atom_bond_count: u8,
        hydrogen_isotopes: [u16; 4],
        radical_state: u8,
    ) -> Self {
        AtomInvariant {
            stereo_parity: 0,
            atomic_number,
            charge,
            aromaticity,
            isotope,
            chirality,
            implicit_hydrogen_count,
            heavy_atom_bond_count,
            hydrogen_isotopes,
            radical_state,
            dative_bonds_accepted: 0,
            atom_class: 0,
        }
    }
}

#[derive(Default, Debug)]
pub struct AdjacencyMatrix {
    pub matrix: Vec<usize>,
    pub words_per_vertex: usize,
    pub number_of_vertices: usize,
}

// impl std::fmt::Display for AdjacencyMatrix {

// }

impl AdjacencyMatrix {
    pub fn set(&mut self, source_index: usize, target_index: usize) {
        let bits_per_word = usize::BITS as usize;
        let word_index = target_index / bits_per_word + source_index * self.words_per_vertex;
        let bit_index = target_index % bits_per_word;
        self.matrix[word_index] |= 1 << (bits_per_word - 1 - bit_index);
    }
}

impl AdjacencyMatrix {
    pub fn new(
        matrix: Vec<usize>,
        words_per_vertex: usize,
        number_of_vertices: usize,
    ) -> AdjacencyMatrix {
        AdjacencyMatrix {
            matrix,
            words_per_vertex,
            number_of_vertices,
        }
    }
}

/// A wrapper around BondOrder that implements Hash trait
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BondOrderWrapper(BondOrder);

impl BondOrderWrapper {
    pub fn new(bond_order: BondOrder) -> Self {
        Self(bond_order)
    }

    pub fn inner(&self) -> BondOrder {
        self.0
    }
}

impl Hash for BondOrderWrapper {
    fn hash<H: Hasher>(&self, state: &mut H) {
        // Use the to_u8 method for hashing
        self.0.to_u8().hash(state);
    }
}

impl From<BondOrder> for BondOrderWrapper {
    fn from(bond_order: BondOrder) -> Self {
        Self(bond_order)
    }
}

#[derive(Debug, Clone, Copy, Hash, PartialEq)]
pub struct AtomLabelImplicitHydrogensNoChirality {
    atomic_number: u8,
    charge: i8,
    aromatic: bool,
    isotope: Option<u16>,
    implicit_hydrogens: u8,
}

impl AtomLabelImplicitHydrogensNoChirality {
    pub fn new(
        atomic_number: u8,
        charge: i8,
        aromatic: bool,
        isotope: Option<u16>,
        implicit_hydrogens: u8,
    ) -> Self {
        Self {
            atomic_number,
            charge,
            aromatic,
            isotope,
            implicit_hydrogens,
        }
    }
}

impl std::cmp::Eq for AtomLabelImplicitHydrogensNoChirality {}

impl std::cmp::PartialOrd for AtomLabelImplicitHydrogensNoChirality {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl std::cmp::Ord for AtomLabelImplicitHydrogensNoChirality {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        (
            self.atomic_number,
            self.charge,
            self.aromatic,
            self.isotope,
            self.implicit_hydrogens,
        )
            .cmp(&(
                other.atomic_number,
                other.charge,
                other.aromatic,
                other.isotope,
                other.implicit_hydrogens,
            ))
    }
}

#[derive(Clone, Copy, Hash, PartialEq)]
pub struct AtomLabelImplicitHydrogens {
    atomic_number: u8,
    charge: i8,
    aromatic: bool,
    chirality: ChiralType,
    implicit_hydrogens: u8,
}

impl std::fmt::Display for AtomLabelImplicitHydrogens {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{:?}{:?}{:?}{:?}{:?}",
            self.atomic_number, self.charge, self.aromatic, self.chirality, self.implicit_hydrogens
        )
    }
}

impl AtomLabelImplicitHydrogens {
    pub fn new(
        atomic_number: u8,
        charge: i8,
        aromatic: bool,
        chirality: ChiralType,
        implicit_hydrogens: u8,
    ) -> Self {
        Self {
            atomic_number,
            charge,
            aromatic,
            chirality,
            implicit_hydrogens,
        }
    }
}

impl std::cmp::Eq for AtomLabelImplicitHydrogens {}

impl std::cmp::PartialOrd for AtomLabelImplicitHydrogens {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        // The same order as `Ord`: reversed, `sort` and `<` disagreed.
        Some(self.cmp(other))
    }
}

impl std::cmp::Ord for AtomLabelImplicitHydrogens {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        (
            self.atomic_number,
            self.charge,
            self.aromatic,
            self.chirality,
            self.implicit_hydrogens,
        )
            .cmp(&(
                other.atomic_number,
                other.charge,
                other.aromatic,
                other.chirality,
                other.implicit_hydrogens,
            ))
    }
}

impl std::fmt::Display for AtomLabel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{:?}C{:?}A{:?}C{:?}I{:?}",
            self.atomic_number, self.charge, self.aromatic, self.chiral_type, self.isotope
        )
    }
}

impl std::fmt::Debug for AtomLabelImplicitHydrogens {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut result = String::new();
        result.push_str(&format!(
            "{:?}C{:?}A{:?}",
            self.atomic_number, self.charge, self.aromatic
        ));
        match self.chirality {
            ChiralType::None => (),
            _ => result.push_str(&format!("{:?}", self.chirality)),
        };
        match self.implicit_hydrogens {
            0 => (),
            _ => result.push_str(&format!("{:?}", self.implicit_hydrogens)),
        };
        write!(f, "{}", result)
    }
}

#[derive(Debug, Clone, Copy, Hash, PartialEq)]
pub struct AtomLabel {
    atomic_number: u8, // This is also used for the bonds orders which are stored as u8, so we can use the same type for both
    charge: i8,
    aromatic: bool,
    isotope: Option<u16>,
    chiral_type: ChiralType,
}

impl AtomLabel {
    pub fn new(
        atomic_number: u8,
        charge: i8,
        aromatic: bool,
        isotope: Option<u16>,
        chiral_type: ChiralType,
    ) -> Self {
        Self {
            atomic_number,
            charge,
            aromatic,
            isotope,
            chiral_type,
        }
    }
}

impl std::cmp::Eq for AtomLabel {}

impl std::cmp::PartialOrd for AtomLabel {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl std::cmp::Ord for AtomLabel {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        (
            self.atomic_number,
            self.charge,
            self.aromatic,
            self.chiral_type,
            self.isotope,
        )
            .cmp(&(
                other.atomic_number,
                other.charge,
                other.aromatic,
                other.chiral_type,
                other.isotope,
            ))
    }
}
pub trait MoleculeGraph: MoleculeCore {
    /// Finds isomorphic mappings between this molecule and a query submolecule.
    ///
    /// Returns a list of maps from target atom index to pattern atom index, or `None` if no match exists.
    fn match_submolecule(
        &self,
        other: &Self,
    ) -> Option<Vec<std::collections::HashMap<usize, usize>>> {
        let mut pattern_edges: Vec<(usize, usize)> = Vec::new();
        let mut pattern_bond_orders: Vec<BondOrder> = Vec::new();
        for atom in 0..other.len() {
            for bond in other.atom_bonds()[atom].iter() {
                if atom < bond.target() {
                    pattern_edges.push((atom, bond.target()));
                    pattern_bond_orders.push(bond.bond_order());
                }
            }
        }

        // Labels decide what may stand for what: element, charge, aromaticity,
        // isotope and whether the atom is a stereocentre, plus exact bond
        // order. This is a structure query, not a query language — see
        // `crate::io::find_cxsmarts_matches` for the latter.
        let search = Monomorphism {
            pattern_node_count: other.len(),
            pattern_edges: &pattern_edges,
            target_node_count: self.len(),
            neighbours: |atom: usize, out: &mut Vec<usize>| {
                out.extend(self.atom_bonds()[atom].iter().map(|bond| bond.target()))
            },
            node_match: |pattern_atom: usize, target_atom: usize| {
                other.get_atom_label(pattern_atom) == self.get_atom_label(target_atom)
            },
            edge_match: |edge_index: usize, first: usize, second: usize| {
                self.atom_bonds()[first]
                    .iter()
                    .find(|bond| bond.target() == second)
                    .map(|bond| bond.bond_order())
                    == Some(pattern_bond_orders[edge_index])
            },
            node_cost: &[],
            order_constraints: &[],
        };

        let matches: Vec<std::collections::HashMap<usize, usize>> = search
            .all()
            .into_iter()
            .map(|assignment| {
                assignment
                    .into_iter()
                    .enumerate()
                    .map(|(pattern_atom, target_atom)| (target_atom, pattern_atom))
                    .collect()
            })
            .collect();

        if matches.is_empty() {
            None
        } else {
            Some(matches)
        }
    }

    /// Returns the adjacency matrix of the molecule graph.
    ///
    /// # Examples
    /// ```
    /// use oxidane::prelude::*;
    /// use oxidane::molecule::graph::MoleculeGraph;
    ///
    /// let mol = MolecularGraph::from_smiles_single("C1=CC=CC=C1").unwrap();
    /// let adjacency_matrix = mol.adjacency_matrix();
    /// assert_eq!(adjacency_matrix.number_of_vertices, mol.len());
    /// ```
    fn adjacency_matrix(&self) -> AdjacencyMatrix {
        let number_of_atoms = self.len();
        let bits_per_word = usize::BITS as usize;
        let words_per_atom = number_of_atoms.div_ceil(bits_per_word);
        let mut matrix: Vec<usize> = vec![0; words_per_atom * number_of_atoms];
        for index in 0..number_of_atoms {
            let Some(bonds) = self.get_atom_bonds(index) else {
                continue;
            };
            for bond in bonds {
                let other_index = bond.target;
                let word_index = other_index / bits_per_word + index * words_per_atom;
                let bit_index = other_index % bits_per_word;
                matrix[word_index] |= 1 << (bits_per_word - 1 - bit_index);
            }
        }
        AdjacencyMatrix::new(matrix, words_per_atom, number_of_atoms)
    }

    fn prepare_canonization(
        &self,
        labels: &[AtomInvariant],
    ) -> Option<(AdjacencyMatrix, Vec<u32>, usize)> {
        // Everything but hydrogen is a vertex, the `*` wildcard (atomic
        // number zero) included: `get_all_heavy_atom_bonds` gives it bonds,
        // and a bond to an atom with no vertex is an index past the matrix.
        let number_of_heavy_atoms = (0..self.len())
            .filter(|&atom| self.is_skeleton_atom(atom))
            .count();

        if number_of_heavy_atoms == 0 {
            return None;
        }
        // A directional bond is a single bond that has been told which way to
        // lean, and the lean is a property of how the SMILES was written rather
        // than of the molecule: the same double bond's substituent reads `/` in
        // one traversal and `\` in the reverse one. Colouring the graph by it
        // put that choice into the canonical labelling, so the same compound
        // written two ways canonicalised two ways -- 341 of PubChem's first
        // key-drift failures. The geometry itself is carried by the cis/trans
        // chiral classes, which are canonicalised under the automorphism group
        // further down, so nothing is lost by reading these as what they are.
        let ignore_direction = |order: BondOrder| match order {
            BondOrder::Up | BondOrder::Down => BondOrder::Single,
            other => other,
        };
        let mut bonds = self.get_all_skeleton_bonds();
        bonds.sort_by_key(|bond| std::cmp::Reverse(ignore_direction(bond.bond_order)));
        let mut number_of_non_single_bonds = 0;
        for bond in &bonds {
            if ignore_direction(bond.bond_order) != BondOrder::Single {
                number_of_non_single_bonds += 1;
            }
        }
        let number_of_vertices = number_of_heavy_atoms + number_of_non_single_bonds;
        let bits_per_word = usize::BITS as usize;
        let words_per_vertex = number_of_vertices.div_ceil(bits_per_word);

        // nauty colouring (`ptn` format): a cell boundary (0) is placed after the
        // last vertex of each colour class; all other entries are 1. Heavy atoms
        // (already ordered by descending invariant) are coloured by invariant;
        // the virtual bond-order vertices are coloured by bond order.
        let mut partition: Vec<u32> = vec![1; number_of_vertices];

        for i in 1..number_of_heavy_atoms {
            if labels[i] != labels[i - 1] {
                partition[i - 1] = 0;
            }
        }
        // Separate the heavy-atom colours from the bond-order vertices.
        partition[number_of_heavy_atoms - 1] = 0;

        let matrix: Vec<usize> = vec![0; words_per_vertex * number_of_vertices];
        let mut matrix = AdjacencyMatrix::new(matrix, words_per_vertex, number_of_vertices);

        // Bonds are sorted by descending order, so all non-single bonds (which get
        // a virtual vertex) come first. Assign one bond vertex per non-single bond
        // and mark a colour boundary wherever the bond order changes.
        let mut bond_vertex = number_of_heavy_atoms;
        let mut last_order: Option<BondOrder> = None;
        for bond in bonds.iter() {
            let source_index = bond.atom1;
            let target_index = bond.atom2;

            let bond_order = ignore_direction(bond.bond_order);
            if bond_order == BondOrder::Single {
                matrix.set(source_index, target_index);
                matrix.set(target_index, source_index);
            } else {
                matrix.set(source_index, bond_vertex);
                matrix.set(bond_vertex, source_index);
                matrix.set(target_index, bond_vertex);
                matrix.set(bond_vertex, target_index);
                if let Some(order) = last_order
                    && order != bond_order
                {
                    partition[bond_vertex - 1] = 0;
                }
                last_order = Some(bond_order);
                bond_vertex += 1;
            }
        }

        partition[number_of_vertices - 1] = 0;

        Some((matrix, partition, number_of_heavy_atoms))
    }

    /// Returns the connected components of the molecule as lists of connected atom indices.
    ///
    /// Separate components represent disconnected molecular fragments (e.g. salts or solvent adducts).
    fn get_components(&self) -> Vec<Vec<usize>> {
        let mut connected_components = vec![];
        let mut visited_atoms = vec![false; self.atomic_numbers().len()];
        let mut stack = Vec::with_capacity(self.atomic_numbers().len());
        while let Some(index) = visited_atoms.iter().position(|&a| !a) {
            let mut component = self.traverse_component(&mut stack, index, &mut visited_atoms);
            component.sort();
            connected_components.push(component);
            stack.clear();
        }
        connected_components
    }

    /// Returns a standardized label for an atom containing all relevant atomic information
    /// in a defined order: atomic_symbol, charge, aromaticity, isotope, chirality
    ///
    /// # Arguments
    /// * 'self' - The molecule containing the atom
    /// * `atom_index` - The index of the atom to get the label for
    ///
    /// # Returns
    /// A `AtomLabel` containing all atom information in a standardized format
    ///
    /// # Example
    /// ```
    /// use oxidane::prelude::*;
    /// use oxidane::molecule::chirality::ChiralType;
    /// use oxidane::molecule::graph::AtomLabel;
    /// let mol = MolecularGraph::from_smiles("[NH3+]").unwrap();
    /// let mol = mol.first().unwrap();
    /// // Nitrogen, charge +1; with no isotope in the SMILES the label falls
    /// // back to the most abundant isotope (14 for N)
    /// assert_eq!(mol.get_atom_label(0), AtomLabel::new(7, 1, false, Some(14), ChiralType::None));
    /// ```
    fn get_atom_label(&self, atom_index: usize) -> AtomLabel {
        let atomic_number = self.atomic_numbers()[atom_index];
        // 2. Charge (c0 for neutral, c1 for +1, c-1 for -1, etc.)
        let charge = self.get_atom_charge(atom_index);
        let isotope = self.get_atom_isotope(atom_index);
        let is_aromatic = self.is_atom_aromatic(atom_index);
        let chiral_type = self.get_chiral_type(atom_index);

        AtomLabel::new(atomic_number, charge, is_aromatic, isotope, chiral_type)
    }

    /// Returns a standardized label for an atom containing all relevant atomic information
    /// in a defined order: atomic_symbol, charge, aromaticity, isotope, chirality, implicit_hydrogen_count
    ///
    /// # Arguments
    /// * `self` - The molecule containing the atom
    /// * `atom_index` - The index of the atom to get the label for
    ///
    /// # Returns
    /// A `AtomLabelImplicitHydrogens` containing all atom information in a standardized format
    ///
    /// # Example
    /// ```
    /// use oxidane::prelude::*;
    /// use oxidane::molecule::graph::AtomLabelImplicitHydrogens;
    /// use oxidane::molecule::chirality::ChiralType;
    /// let mol = MolecularGraph::from_smiles("[NH3+]").unwrap();
    /// let mol = mol.first().unwrap();
    /// assert_eq!(mol.get_atom_label_with_hydrogens(0), AtomLabelImplicitHydrogens::new(7,1,false,ChiralType::None,3)); // Nitrogen, charge +1
    /// ```
    fn get_atom_label_with_hydrogens(&self, atom_index: usize) -> AtomLabelImplicitHydrogens {
        let atomic_number = self.atomic_numbers()[atom_index];
        let charge = self.get_atom_charge(atom_index);
        let is_aromatic = self.is_atom_aromatic(atom_index);
        let implicit_hydrogen_count = self.number_of_bonded_element(atom_index, 1);
        let chiral_type = self.get_chiral_type(atom_index);

        AtomLabelImplicitHydrogens::new(
            atomic_number,
            charge,
            is_aromatic,
            chiral_type,
            implicit_hydrogen_count as u8,
        )
    }

    /// Returns a standardized label for an atom containing all relevant atomic information
    /// in a defined order: atomic_symbol, charge, aromaticity, isotope, chirality, implicit_hydrogen_count
    ///
    /// # Arguments
    /// * `self` - The molecule containing the atom
    /// * `atom_index` - The index of the atom to get the label for
    ///
    /// # Returns
    /// A `AtomLabelImplicitHydrogens` containing all atom information in a standardized format
    ///
    /// # Example
    /// ```
    /// use oxidane::prelude::*;
    /// use oxidane::molecule::graph::AtomLabelImplicitHydrogens;
    /// use oxidane::molecule::chirality::ChiralType;
    /// let mol = MolecularGraph::from_smiles("[NH3+]").unwrap();
    /// let mol = mol.first().unwrap();
    /// assert_eq!(mol.get_atom_label_with_hydrogens(0), AtomLabelImplicitHydrogens::new(7,1,false,ChiralType::None,3)); // Nitrogen, charge +1
    /// ```
    fn get_atom_invariant(&self, atom_index: usize) -> AtomInvariant {
        let atomic_number = self.atomic_numbers()[atom_index];
        let charge = self.get_atom_charge(atom_index);
        let is_aromatic = self.is_atom_aromatic(atom_index);
        let chiral_type = self.get_chiral_type(atom_index);
        // The isotope as *written*, not the element's most abundant one. They
        // differ only where the input said `[12C]`, which the writer keeps and
        // the canonizer could not see: `C1[12CH2]C=CC=C1` and
        // `[12CH2]1CC=CC=C1` are the same molecule, and defaulting the label to
        // 12 for every carbon left nothing to tell the two ring positions
        // apart, so the bracket stayed wherever the input put it.
        let isotope = self.get_isotope(atom_index).unwrap_or(0);
        let radical_state = self.radical_states().get(atom_index).copied().unwrap_or(0);
        let Some(bonds) = self.get_atom_bonds(atom_index) else {
            return AtomInvariant::new(
                atomic_number,
                charge,
                is_aromatic,
                isotope,
                chiral_type,
                0,
                0,
                [0; 4],
                radical_state,
            );
        };
        let heavy_atom_bond_count = bonds
            .iter()
            .filter(|bond| self.atomic_numbers()[bond.target] != 1)
            .count();
        let implicit_hydrogen_count = bonds.len() - heavy_atom_bond_count;
        let mut hydrogen_isotopes = [0u16; 4];
        let mut written = 0;
        for bond in bonds.iter() {
            if self.atomic_numbers()[bond.target] != 1 || written == hydrogen_isotopes.len() {
                continue;
            }
            hydrogen_isotopes[written] = self.get_isotope(bond.target).unwrap_or(0);
            written += 1;
        }
        hydrogen_isotopes.sort_unstable_by(|first, second| second.cmp(first));

        let mut invariant = AtomInvariant::new(
            atomic_number,
            charge,
            is_aromatic,
            isotope,
            chiral_type,
            implicit_hydrogen_count as u8,
            heavy_atom_bond_count as u8,
            hydrogen_isotopes,
            radical_state,
        );
        invariant.dative_bonds_accepted = bonds
            .iter()
            .filter(|bond| bond.bond_order() == BondOrder::CoordinateIn)
            .count() as u8;
        invariant
    }
}

/// The helpers behind [`MoleculeGraph`], kept out of the public API.
pub(crate) trait GraphInternals: MoleculeGraph {
    fn traverse_component(
        &self,
        stack: &mut Vec<usize>,
        start: usize,
        visited_atoms: &mut [bool],
    ) -> Vec<usize> {
        let mut current_component = Vec::new();
        stack.push(start);
        visited_atoms[start] = true;

        while let Some(index) = stack.pop() {
            current_component.push(index);
            let Some(bonds) = self.get_atom_bonds(index) else {
                debug_assert!(false, "no bonds for atom {index}: out of bounds access");
                continue;
            };
            for &bond in bonds {
                let target = bond.target();
                if !visited_atoms[target] {
                    stack.push(target);
                    visited_atoms[target] = true;
                }
            }
        }

        current_component
    }

    fn to_ungraph_with_edge_nodes_and_implicit_hydrogens(
        &self,
    ) -> UnGraph<AtomLabelImplicitHydrogens, ()> {
        let mut graph = UnGraph::<AtomLabelImplicitHydrogens, ()>::default();
        let mut atom_indices = IntMap::<usize, NodeIndex>::default();
        let mut bond_indices = FxHashMap::<(usize, usize), NodeIndex>::default();

        for (index, _) in self.atomic_numbers().iter().enumerate() {
            if self.atomic_numbers()[index] == 1 {
                continue;
            }
            let label = self.get_atom_label_with_hydrogens(index);
            let node_index = graph.add_node(label);
            atom_indices.insert(index, node_index);
        }

        for (index, bonds) in self.atom_bonds().iter().enumerate() {
            for bond in bonds {
                let target = bond.target();

                if self.atomic_numbers()[index] == 1 || self.atomic_numbers()[target] == 1 {
                    continue;
                }

                if index < target {
                    let bond_order = bond.bond_order();
                    let source_atom = atom_indices[&index];
                    let target_atom = atom_indices[&target];
                    if bond_order == BondOrder::Single || bond_order == BondOrder::Aromatic {
                        graph.add_edge(source_atom, target_atom, ());
                        continue;
                    }
                    // Only process each bond once
                    let bond_label = AtomLabelImplicitHydrogens::new(
                        bond.bond_order().to_u8(),
                        0,
                        false,
                        ChiralType::None,
                        0,
                    );
                    let bond_node = graph.add_node(bond_label);
                    bond_indices.insert((index, target), bond_node);

                    // Connect atoms to bond
                    graph.add_edge(source_atom, bond_node, ());
                    graph.add_edge(target_atom, bond_node, ());
                }
            }
        }

        graph
    }
}

impl<M: MoleculeGraph + ?Sized> GraphInternals for M {}
