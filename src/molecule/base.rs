use crate::bitset::BitSet;
use crate::molecule::bond::BondSet;
use crate::molecule::bond::Bonds;
use crate::{
    atom::Atom,
    molecular_formula::MolecularFormula,
    molecule::{
        bond::{Bond, BondOrder, BondTarget},
        chirality::{ChiralClass, ChiralType},
        graph::SmilesTree,
        traits::*,
        utils::order_tuple,
    },
};
use chemistry_consts::ElementProperties;
use rustc_hash::FxHashSet;

pub trait Molecule:
    MoleculeCore + MoleculeExperimental + MoleculeAromaticity + MoleculeGraph
{
}

pub trait MoleculeCore {
    fn atom_bonds(&self) -> &Vec<Bonds>;
    fn atom_bonds_mut(&mut self) -> &mut Vec<Bonds>;
    fn atomic_numbers(&self) -> &[u8];
    fn atomic_numbers_mut(&mut self) -> &mut Vec<u8>;
    fn chiral_classes(&self) -> Option<&[ChiralClass]>;
    fn chiral_classes_mut(&mut self) -> Option<&mut Vec<ChiralClass>>;
    fn initialize_chiral_classes(&mut self);
    fn charges(&self) -> &[i8];
    fn charges_mut(&mut self) -> &mut Vec<i8>;
    fn isotopes(&self) -> Option<&Vec<u16>>;
    fn isotopes_mut(&mut self) -> &mut Option<Vec<u16>>;
    fn atom_classes(&self) -> &Option<Vec<usize>>;
    fn atom_classes_mut(&mut self) -> &mut Option<Vec<usize>>;
    fn from_atoms(atoms: &[Atom]) -> Self;
    fn radical_states(&self) -> &[u8];
    fn radical_states_mut(&mut self) -> &mut Vec<u8>;
    /// Extends the per-atom vectors this representation carries beyond the ones
    /// the trait knows about, so that [`MoleculeCore::add_atom`] keeps them in
    /// step with the rest.
    ///
    /// `MolecularGeometry` indexes `positions` directly, and adding an atom without
    /// this left it shorter than the atom count — reading an SDF that omits its
    /// hydrogens and adding them gave twelve atoms and six positions, and the
    /// next thing to ask for a distance panicked.
    fn push_atom_extras(&mut self, _atom: &Atom) {}

    /// The counterpart of [`MoleculeCore::push_atom_extras`] for the last atom.
    fn pop_atom_extras(&mut self) {}

    /// The counterpart of [`MoleculeCore::push_atom_extras`] for one atom.
    fn remove_atom_extras(&mut self, _atom_index: usize) {}

    fn pop_atom(&mut self) {
        self.atomic_numbers_mut().pop();
        self.charges_mut().pop();
        self.radical_states_mut().pop();
        self.atom_bonds_mut().pop();
        if let Some(classes) = self.atom_classes_mut() {
            classes.pop();
        }
        if let Some(chirals) = self.chiral_classes_mut() {
            chirals.pop();
        }
        if let Some(isotopes) = self.isotopes_mut() {
            isotopes.pop();
        }
        self.pop_atom_extras();
    }

    fn remove_atom(&mut self, atom_index: usize) {
        self.atomic_numbers_mut().remove(atom_index);
        self.charges_mut().remove(atom_index);
        self.radical_states_mut().remove(atom_index);
        self.atom_bonds_mut().remove(atom_index);
        if let Some(classes) = self.atom_classes_mut() {
            classes.remove(atom_index);
        }
        if let Some(chirals) = self.chiral_classes_mut() {
            chirals.remove(atom_index);
        }
        if let Some(isotopes) = self.isotopes_mut() {
            isotopes.remove(atom_index);
        }
        self.remove_atom_extras(atom_index);

        for current_atom_bonds in self.atom_bonds_mut() {
            current_atom_bonds.retain(|bond| bond.target() != atom_index);

            // Update indices of bonds that pointed to atoms after the deleted one
            for bond in current_atom_bonds.iter_mut() {
                if bond.target() > atom_index {
                    bond.set_target(bond.target() - 1);
                }
            }
        }
    }

    fn get_atomic_symbol(&self, atom_index: usize) -> Option<&str> {
        self.atomic_numbers().get(atom_index)?.atomic_symbol()
    }

    fn len(&self) -> usize {
        self.atomic_numbers().len()
    }

    fn is_empty(&self) -> bool {
        self.atomic_numbers().is_empty()
    }

    fn is_radical(&self) -> bool {
        self.radical_states()
            .iter()
            .any(|&radical_state| radical_state > 0)
    }

    /// Checks if an atom has a plausible valency based on its element type, charge, and bonding.
    ///
    /// Checks an upper bound on occupied valence, including each unpaired electron.
    /// Neutral phosphorus permits up to five and sulfur up to six; other elements
    /// use their largest nonnegative tabulated valence. Formal charges use the
    /// group-based adjustment used by hydrogen perception. Underfilled atoms and
    /// elements without a valence model are allowed, so this is a plausibility
    /// check, not a full chemical validator.
    ///
    /// # Examples
    /// ```
    /// use oxidane::prelude::*;
    /// let molecule = MolecularGraph::from_smiles("C").unwrap();
    /// let molecule = molecule.first().unwrap();
    /// assert!(molecule.has_plausible_valency(0)); // Carbon with 4 bonds is plausible
    ///
    /// let molecule = MolecularGraph::from_smiles("C=O").unwrap();
    /// let molecule = molecule.first().unwrap();
    /// assert!(molecule.has_plausible_valency(1)); // Oxygen with 2 bonds is plausible
    ///
    /// let molecule = MolecularGraph::from_smiles("OS(=O)(=O)O").unwrap();
    /// let molecule = molecule.first().unwrap();
    /// assert!(molecule.has_plausible_valency(1)); // Sulfur with valence six
    /// ```
    fn has_plausible_valency(&self, atom_index: usize) -> bool {
        let Some(&element) = self.atomic_numbers().get(atom_index) else {
            return false;
        };
        let Some(valences) = element.valencies() else {
            // No covalent model for this element (e.g. a transition metal).
            return true;
        };
        let maximum = match element {
            // The constants table also lists P(VII); ordinary covalent
            // phosphorus is limited to five here, sulfur to six.
            15 => 5,
            16 => 6,
            _ => valences.filter(|&v| v >= 0).max().unwrap_or(0) as i16,
        };
        // Use the same group-based charge adjustment as hydrogen perception,
        // but widen before arithmetic so even extreme i8 charges cannot overflow.
        let charge = self.get_atom_charge(atom_index) as i16;
        let shift = match element {
            5 | 13 | 31 | 49 | 81 => -charge,
            6 | 14 | 32 | 50 | 82 => -charge.abs(),
            7 | 15 | 33 | 51 | 83 | 8 | 16 | 34 | 52 | 84 | 9 | 17 | 35 | 53 | 85 => charge,
            _ => -charge.abs(),
        };
        let radicals = self.radical_states().get(atom_index).copied().unwrap_or(0) as i16;
        let occupied = self.actual_valency(atom_index) as i16 + radicals;
        occupied <= maximum + shift
    }

    fn get_atomic_number(&self, atom_index: usize) -> u8 {
        self.atomic_numbers()[atom_index]
    }

    fn set_atom_class(&mut self, atom_index: usize, class: usize) {
        if let Some(classes) = self.atom_classes_mut() {
            classes[atom_index] = class;
        } else {
            let size = self.atomic_numbers().len();
            let mut classes = vec![0; size];
            classes[atom_index] = class;
            *self.atom_classes_mut() = Some(classes);
        }
    }

    /// Compares the electronegativities of two atoms based on the Pauling Scale, for detailed Values see the chemistry_consts crate
    ///
    /// # Arguments
    /// * 'atom1_index' - The index of the first atom.
    /// * 'atom2_index' - The index of the second atom.
    ///
    /// # Example
    ///
    /// ```
    /// use oxidane::prelude::*;
    /// let molecule = MolecularGeometry::from_xyz("tests/ethane.xyz").unwrap().remove(0);
    ///
    /// assert_eq!(molecule.cmp_electronegativities(0, 1), std::cmp::Ordering::Equal);
    /// ```
    fn cmp_electronegativities(
        &self,
        atom1_index: usize,
        atom2_index: usize,
    ) -> std::cmp::Ordering {
        self.electronegativity(atom1_index)
            .cmp(&self.electronegativity(atom2_index))
    }

    /// Returns the Pauling electronegativity of the atom at the specified index scaled by 100
    ///
    /// # Arguments
    /// * 'atom_index' - The index of the atom for which to retrieve the electronegativity.
    ///
    /// # Returns
    /// An `Option` containing the electronegativity value as a `u16` if the atom index is valid, `None` otherwise.
    ///
    /// # Example
    ///
    /// ```
    /// use oxidane::prelude::*;
    /// let molecule = MolecularGeometry::from_xyz("tests/ethane.xyz").unwrap().remove(0);
    /// assert_eq!(molecule.electronegativity(0), Some(255)); // Carbon's electronegativity
    /// assert_eq!(molecule.electronegativity(2), Some(220)); // Hydrogen's electronegativity
    /// ```
    fn electronegativity(&self, atom_index: usize) -> Option<u16> {
        self.atomic_numbers().get(atom_index)?.electronegativity()
    }

    /// Calculates the formal oxidation state of an atom by comparing electronegativities across its bonds.
    ///
    /// # Examples
    ///
    /// ```
    /// use oxidane::prelude::*;
    /// let molecule = MolecularGeometry::from_xyz("tests/ethane.xyz").unwrap().remove(0);
    /// assert_eq!(molecule.get_oxidation_state(0), -3);
    /// ```
    fn get_oxidation_state(&self, atom_index: usize) -> i8 {
        let mut state = self.get_atom_charge(atom_index);
        for bond in self.get_atom_bonds(atom_index).unwrap_or_default() {
            let target = bond.target();
            match self.cmp_electronegativities(atom_index, target) {
                std::cmp::Ordering::Less => state += 1,
                std::cmp::Ordering::Greater => state -= 1,
                _ => continue,
            }
        }
        state
    }

    /// Number of bonded neighbors matching element `element`, or 0 if `atom_index` is out of bounds.
    fn number_of_bonded_element(&self, atom_index: usize, element: u8) -> usize {
        let Some(bonds) = self.get_atom_bonds(atom_index) else {
            return 0;
        };
        bonds
            .iter()
            .filter(|bond| self.atomic_numbers()[bond.target()] == element)
            .count()
    }

    fn expected_valency(&self, atom_index: usize) -> Option<i8> {
        self.atomic_numbers()[atom_index].valencies()?.next()
    }

    /// Actual valency of an atom. Fractional aromatic valencies round down.
    fn actual_valency(&self, atom_index: usize) -> i8 {
        // A directional mark is not a bond order; it says which side of a
        // double bond a substituent sits on, and the bond underneath it is
        // whatever it would otherwise have been. Between two aromatic atoms
        // that is an aromatic bond, worth three half-units rather than the two
        // a single bond gets. Counting it as single leaves the atom looking
        // half a bond short, which rounds up to a whole missing hydrogen:
        // `c1/ccccc1` gained a second hydrogen on the marked carbon, and its
        // ring then had no Kekulé structure at all.
        let directional = |target: usize| {
            if self.sits_in_an_aromatic_ring(atom_index) && self.sits_in_an_aromatic_ring(target) {
                3
            } else {
                2
            }
        };
        (self.atom_bonds()[atom_index]
            .iter()
            .map(|bond| match bond.bond_order() {
                BondOrder::Single => 2,
                BondOrder::Up | BondOrder::Down => directional(bond.target()),
                BondOrder::Double => 4,
                BondOrder::Triple => 6,
                BondOrder::Quadruple => 8,
                BondOrder::Aromatic => 3,
                // A dative bond counts toward the acceptor's valence only, as
                // RDKit has it: `[n]->[Ag+]` stays a pyridine, and the boron
                // of `C[NH2]->[BH3]` is four bonds into its valence.
                BondOrder::Coordinate => 0,
                BondOrder::CoordinateIn => 2,
            })
            .sum::<i8>())
            / 2
    }

    /// Degree of an atom, calculated as actual valency plus radicals minus effective valency.
    fn get_atom_degree(&self, atom_index: usize) -> Option<i8> {
        let actual_valency = self.actual_valency(atom_index);
        let charge = self.get_atom_charge(atom_index);
        // Every unpaired electron takes up a bonding slot, so a diradical
        // accounts for two. An absent entry means none; some sources leave the
        // vector empty rather than filling it with zeros.
        let radicals = self.radical_states().get(atom_index).copied().unwrap_or(0) as i8;
        let atomic_number = self.atomic_numbers()[atom_index];
        let effective = effective_valency(atomic_number, charge)?;
        Some(actual_valency + radicals - effective)
    }

    fn get_atom_isotope(&self, atom_index: usize) -> Option<u16> {
        if atom_index >= self.len() {
            return None;
        }
        let Some(isotope) = self.get_isotope(atom_index) else {
            let atomic_number = self.atomic_numbers()[atom_index];
            let isotope = atomic_number.most_abundant_isotope();
            return isotope;
        };
        Some(isotope)
    }

    /// Removes every isotope label that names its element's most abundant
    /// isotope, and returns whether there was one.
    ///
    /// `[39K+]`, `[12CH4]` and `[1H]` say what an unlabelled atom is already
    /// taken to be: every monoisotopic mass, formula match and isotope pattern
    /// starts from the most abundant isotope. A database record that carries
    /// such a label -- InChI's `/i1+0` on potassium is one -- almost always
    /// means the natural element, and keeping the label would split one
    /// compound into two keys. Labels on any other isotope are kept: `[13C]`,
    /// `[2H]` and `[18F]` are tracers, internal standards and radiotracers, and
    /// are different compounds. So is `[64Cu]`, though InChI's `/i1+0` on
    /// copper spells it, because 64 is copper's rounded average mass and not
    /// its main isotope.
    ///
    /// A stereocentre that only the label made is no longer one; the canonical
    /// writer drops its tag.
    ///
    /// ```
    /// use oxidane::prelude::*;
    ///
    /// let mut molecule = MolecularGraph::from_smiles_single("[12CH3][13CH2]O").unwrap();
    /// assert!(molecule.remove_natural_isotope_labels());
    /// assert_eq!(molecule.to_smiles(), MolecularGraph::from_smiles_single("C[13CH2]O").unwrap().to_smiles());
    /// ```
    fn remove_natural_isotope_labels(&mut self) -> bool {
        use chemistry_consts::ElementProperties;
        let elements: Vec<u8> = self.atomic_numbers().to_vec();
        let Some(isotopes) = self.isotopes_mut() else {
            return false;
        };
        let mut removed = false;
        for (isotope, element) in isotopes.iter_mut().zip(elements) {
            if *isotope != 0 && element.most_abundant_isotope() == Some(*isotope) {
                *isotope = 0;
                removed = true;
            }
        }
        if isotopes.iter().all(|&isotope| isotope == 0) {
            *self.isotopes_mut() = None;
        }
        removed
    }

    /// Degree of all atoms in the molecule.
    fn degrees(&self) -> Vec<i8> {
        self.atomic_numbers()
            .iter()
            .enumerate()
            .map(|(index, _)| self.get_atom_degree(index).unwrap_or(0))
            .collect()
    }

    /// Sums exact masses of explicitly labelled isotopes and default monoisotopic
    /// element masses for unlabelled atoms. Returns NaN if a written isotope has
    /// no tabulated mass. Wildcard labels contribute zero.
    fn monoisotopic_mass(&self) -> f64 {
        self.atomic_numbers()
            .iter()
            .enumerate()
            .map(|(index, &element)| match self.get_isotope(index) {
                Some(mass_number) => {
                    crate::atom::isotope_mass(element, mass_number).unwrap_or(f64::NAN)
                }
                None => element.monoisotopic_mass().unwrap_or(0.0),
            })
            .sum::<f64>()
    }

    /// Number of atoms in the molecule.
    fn number_of_atoms(&self) -> usize {
        self.atomic_numbers().len()
    }

    /// Net formal charge of the molecule, summing charges across all atoms.
    fn formal_charge(&self) -> i32 {
        self.charges().iter().sum::<i8>() as i32
    }

    /// Formal charge of the atom at `atom_index`.
    fn get_atom_charge(&self, atom_index: usize) -> i8 {
        self.charges()[atom_index]
    }

    /// Mutable reference to the formal charge of the atom at `atom_index`.
    fn get_atom_charge_mut(&mut self, atom_index: usize) -> &mut i8 {
        &mut self.charges_mut()[atom_index]
    }

    /// The isotope **explicitly stated** for an atom, if any.
    ///
    /// `None` means the SMILES (or file) left it unspecified, not that the
    /// atom has no mass number — use [`MoleculeCore::get_atom_isotope`] for
    /// the effective mass number, which falls back to the element's most
    /// abundant isotope. The distinction is what lets `to_smiles` write
    /// `[13C]` where it was asked for and plain `C` where it was not.
    fn get_isotope(&self, atom_index: usize) -> Option<u16> {
        self.isotopes()
            .and_then(|isotopes| isotopes.get(atom_index).copied())
            .filter(|&isotope| isotope != 0)
    }

    /// Chiral class of the atom at `atom_index`, or [`ChiralClass::None`] if unspecified.
    fn get_chiral_class(&self, atom_index: usize) -> ChiralClass {
        self.chiral_classes()
            .and_then(|chirals| chirals.get(atom_index).copied())
            .unwrap_or(ChiralClass::None)
    }

    /// Returns `true` if the atom at `atom_index` has a non-zero radical state.
    fn is_atom_radical(&self, atom_index: usize) -> bool {
        self.radical_states()
            .get(atom_index)
            .is_some_and(|&state| state > 0)
    }

    /// Sets the radical state of the atom at `atom_index`.
    fn set_atom_radical_state(&mut self, atom_index: usize, radical_state: u8) {
        if atom_index < self.radical_states().len() {
            self.radical_states_mut()[atom_index] = radical_state;
        } else {
            debug_assert!(
                false,
                "atom index out of bounds, could not set radical state"
            );
        }
    }

    fn set_atom_charge(&mut self, atom_index: usize, charge: i8) {
        if atom_index < self.charges().len() {
            self.charges_mut()[atom_index] = charge;
        } else {
            debug_assert!(false, "atom index out of bounds, could not set charge");
        }
    }
    fn get_atom_class(&self, atom_index: usize) -> usize {
        let reference = self.atom_classes().as_ref();
        reference.map_or(0, |classes| classes[atom_index])
    }

    fn get_edges(&self) -> Vec<(usize, usize)> {
        self.atom_bonds()
            .iter()
            .enumerate()
            .flat_map(|(atom_index, bonds)| {
                bonds.iter().filter_map(move |bond| {
                    if atom_index < bond.target() {
                        Some((atom_index, bond.target()))
                    } else {
                        None
                    }
                })
            })
            .collect()
    }
    fn get_edges_with_type(&self) -> Vec<(usize, usize, BondOrder)> {
        self.atom_bonds()
            .iter()
            .enumerate()
            .flat_map(|(atom_index, bonds)| {
                bonds.iter().map(move |bond| {
                    if atom_index < bond.target() {
                        Some((atom_index, bond.target(), bond.bond_order()))
                    } else {
                        None
                    }
                })
            })
            .flatten()
            .collect()
    }

    fn get_chiral_type(&self, atom_index: usize) -> ChiralType {
        let chiral_class = self.get_chiral_class(atom_index);

        match chiral_class {
            ChiralClass::None => ChiralType::None,
            ChiralClass::Clockwise => ChiralType::TH,
            ChiralClass::Counterclockwise => ChiralType::TH,
            ChiralClass::SP(_) => ChiralType::SP,
            ChiralClass::TB(_) => ChiralType::TB,
            ChiralClass::OH(_) => ChiralType::OH,
            ChiralClass::AL(_) => ChiralType::AL,
            ChiralClass::TH(_) => ChiralType::TH,
            ChiralClass::CisTransClockwise => ChiralType::CisTrans,
            ChiralClass::CisTransCounterclockwise => ChiralType::CisTrans,
        }
    }

    fn get_atom_bonds(&self, atom_index: usize) -> Option<&[BondTarget]> {
        self.atom_bonds()
            .get(atom_index)
            .map(|bonds| bonds.as_slice())
    }

    fn get_atom_bonds_mut(&mut self, atom_index: usize) -> Option<&mut [BondTarget]> {
        self.atom_bonds_mut()
            .get_mut(atom_index)
            .map(|bonds| bonds.as_mut_slice())
    }

    /// Checks if the molecule has any stereochemistry
    ///
    /// # Returns
    /// A boolean indicating whether the molecule has stereochemistry
    ///
    /// # Example
    /// ```
    /// use oxidane::prelude::*;
    /// let molecule = MolecularGraph::from_smiles("C[C@H](N)O").unwrap();
    /// let molecule = molecule.first().unwrap();
    /// assert_eq!(molecule.has_stereochemistry(), true);
    /// ```
    fn has_stereochemistry(&self) -> bool {
        self.chiral_classes()
            .is_some_and(|classes| classes.iter().any(|class| class != &ChiralClass::None))
    }

    /// Discards atom stereo classes and directional bond marks without
    /// changing connectivity or atom indices. A directional bond inside an
    /// aromatic system retains its underlying aromatic order; other marked
    /// bonds become single. No hydrogens are added or removed.
    fn remove_stereochemistry(&mut self) {
        let replacements: Vec<_> = self
            .atom_bonds()
            .iter()
            .enumerate()
            .flat_map(|(a, bonds)| {
                bonds.iter().filter_map(move |bond| {
                    matches!(bond.bond_order(), BondOrder::Up | BondOrder::Down)
                        .then_some((a, bond.target()))
                })
            })
            .map(|(a, b)| {
                let order = if self.sits_in_an_aromatic_ring(a) && self.sits_in_an_aromatic_ring(b)
                {
                    BondOrder::Aromatic
                } else {
                    BondOrder::Single
                };
                (a, b, order)
            })
            .collect();
        if let Some(classes) = self.chiral_classes_mut() {
            classes.fill(ChiralClass::None);
        }
        for (a, b, order) in replacements {
            for bond in &mut self.atom_bonds_mut()[a] {
                if bond.target() == b {
                    bond.bond_order = order;
                }
            }
        }
    }

    fn molecular_formula(&self) -> MolecularFormula
    where
        Self: Molecule + Sized,
    {
        MolecularFormula::from_molecule(self)
    }

    fn is_chiral(&self) -> bool {
        self.chiral_classes()
            .is_some_and(|classes| classes.iter().any(|class| class != &ChiralClass::None))
    }

    /// Gets the path of atoms in the order they would be visited during SMILES string generation
    ///
    /// # Returns
    /// A vector of atom indices in the order they are visited when generating a SMILES string
    ///
    /// # Example
    /// ```
    /// use oxidane::prelude::*;
    /// let mol = MolecularGraph::from_smiles("CC(=O)C").unwrap()[0].clone();
    /// let path = mol.get_smiles_path();
    /// // Acetone's four heavy atoms, each once; hydrogens are not traversed.
    /// assert_eq!(path.len(), 4);
    /// let mut sorted = path.clone();
    /// sorted.sort_unstable();
    /// assert_eq!(sorted, vec![0, 1, 2, 3]);
    /// ```
    fn get_smiles_path(&self) -> Vec<usize> {
        let mut path = Vec::with_capacity(self.len());
        let mut visited = vec![false; self.len()];
        for i in 0..self.len() {
            if self.atomic_numbers()[i] == 1 {
                visited[i] = true;
            }
        }

        // Start from each unvisited atom to handle disconnected components
        for start in 0..self.len() {
            if !visited[start] {
                self.visit_atom_for_path(start, &mut visited, &mut path);
            }
        }

        path
    }

    fn is_atom_chiral(&self, atom_index: usize) -> bool {
        self.get_chiral_class(atom_index) != ChiralClass::None
    }

    fn is_atom_aromatic(&self, atom_index: usize) -> bool {
        self.get_atom_bonds(atom_index)
            .unwrap()
            .iter()
            .any(|bond| bond.bond_order() == BondOrder::Aromatic)
    }

    /// Whether `atom_index` can take another bond: an atom holds at most
    /// [`crate::atom::BOND_CAPACITY`], in place rather than on the heap.
    fn has_room_for_bond(&self, atom_index: usize) -> bool {
        self.atom_bonds()
            .get(atom_index)
            .is_some_and(|bonds| bonds.len() < crate::atom::BOND_CAPACITY)
    }

    /// Appends `atom`, bonded to the atoms its bonds name.
    ///
    /// # Panics
    ///
    /// If one of those atoms is already full; see [`Self::has_room_for_bond`].
    fn add_atom(&mut self, atom: Atom) {
        let index = self.atomic_numbers().len();
        // An isotope on the new atom has to be recorded even when the molecule
        // was not carrying isotopes at all, which means backfilling the atoms
        // already there with "natural abundance" first.
        if atom.isotope.is_some() && self.isotopes().is_none() {
            *self.isotopes_mut() = Some(vec![0; index]);
        }
        if atom.atom_class.is_some() && self.atom_classes().is_none() {
            *self.atom_classes_mut() = Some(vec![0; index]);
        }
        self.atomic_numbers_mut().push(atom.atomic_number);
        for bond in &atom.bonds {
            self.atom_bonds_mut()[bond.target()].push(BondTarget::single(index));
        }
        self.charges_mut().push(atom.charge);
        self.radical_states_mut().push(atom.radical_state);
        if self.chiral_classes().is_some() {
            self.chiral_classes_mut().unwrap().push(atom.chiral_class);
        }
        if let Some(isotopes) = self.isotopes_mut() {
            isotopes.push(atom.isotope.unwrap_or(0));
        }
        if let Some(classes) = self.atom_classes_mut() {
            classes.push(atom.atom_class.unwrap_or(0));
        }
        self.push_atom_extras(&atom);
        self.atom_bonds_mut().push(atom.bonds);
    }

    /// Bonds `source` and `target`, `bond_order` read from `source`: a
    /// [`BondOrder::Coordinate`] makes `source` the donor.
    ///
    /// # Panics
    ///
    /// If either is already full; see [`Self::has_room_for_bond`]. Code that
    /// adds bonds an input asked for checks first and reports the input.
    fn add_bond(&mut self, source: usize, target: usize, bond_order: BondOrder) {
        self.atom_bonds_mut()[source].push(BondTarget::new(target, bond_order));
        self.atom_bonds_mut()[target].push(BondTarget::new(source, bond_order.reversed()));
    }

    fn add_hydrogens(&mut self) {
        self.add_hydrogens_with_valences(&[]);
    }

    /// Adds hydrogens as [`MoleculeCore::add_hydrogens`] does, except for the
    /// atoms `valences` gives an explicit total valence for.
    ///
    /// A MOL file can state an atom's valence outright, which is how it says
    /// "this one takes no hydrogen" for something the valence model would
    /// otherwise fill: RDKit writes 15, the format's spelling of zero valence,
    /// on a bare potassium, and 3 on a germanium bonded to three ethyls.
    /// Without this both came back with a hydrogen the file had ruled out.
    /// An entry of `None`, or an index past the end, means "use the model".
    fn add_hydrogens_with_valences(&mut self, valences: &[Option<u8>]) {
        // How many hydrogens each atom is short of the valence its bonds have
        // already reached into -- the smallest of its element's normal valences
        // that they have not outgrown, which is what OpenSMILES asks for and
        // what every other toolkit fills by. `OS=O` is sulfurous acid, its
        // sulfur three bonds into a valence of four and so one hydrogen short;
        // against sulfur's valence of two it looked already over and got none.
        // `MoleculeCore::get_atom_degree` keeps the narrower reading, because
        // aromaticity, hybridization and Crippen all measure against it and
        // mean it.
        //
        // The exemption is written against the atom's *bonds*. `actual_valency`
        // prices an aromatic bond above a single one, so thiophene's sulfur
        // measures three and this would find it a bond short of four and hand
        // it a hydrogen it has no room for. The atom's aromatic flag is not the
        // test: a ring perception has **rejected** keeps the orders that made it
        // look aromatic, so the flag reads false while the valency still reads
        // three. Nor is ring membership the test -- that loses a cyclic
        // H-phosphonate, whose phosphorus is four bonds into a valence of five
        // and genuinely one hydrogen short.
        //
        // The cost: where two writings of one compound
        // leave an atom with different bond orders -- which happens wherever
        // perception refuses a ring one way and not the other -- the rule turns
        // that difference into a hydrogen, and `normalize`'s answer stops
        // matching the molecule it was written from: seven merocyanine dyes and
        // a germanium macrocycle do that, over thirty million records. Taking
        // the rule out costs more. Dialkyl H-phosphonates are then written
        // `[P](OC)(OC)=O`, whose bracket makes `assign_radicals` give the
        // phosphorus an unpaired electron on the way back in, so the answer no
        // longer shares a key with what it came from -- twelve of those in the
        // first four hundred thousand records alone, and `OS=O` loses its
        // answer entirely. Both costs are the same underlying defect: an atom
        // whose valence two readings disagree about. Fixing that upstream is
        // what would settle it.
        let degrees = self.degrees();
        let shortfalls: Vec<i8> = (0..self.len())
            .map(|index| {
                // An aromatic bond has no whole number of π units, and a
                // *directional* one has no settled order at all -- the mark says
                // which side a substituent sits on, and what lies under it is
                // decided later, by perception. `actual_valency` already prices
                // such a bond at three half-units when the atom sits in a ring
                // the input wrote aromatic, so measuring the atom here and then
                // topping it up counts the same bond two ways.
                //
                // Hydrogens are filled before `localize_aromatic_bonds` and
                // `aromatize` have run, so the aromaticity in question is the
                // one the *input asserted*, which perception may go on to
                // refuse. A merocyanine dye writes `/s/c(...)`; its sulfur was
                // read as valence three, given a hydrogen, and then the ring was
                // rejected -- leaving an ordinary sulfide carrying a hydrogen it
                // cannot have, and a formula one heavier than the molecule.
                //
                // What counts as unsettled is whatever `actual_valency` priced
                // above a single bond, which `has_an_unsettled_bond` asks in
                // those same terms -- so the ring atom whose bonds all carry
                // marks is caught too, and not merely the one with an aromatic
                // bond left to be recognised by. Asking the narrower question
                // cost four quinoid macrocycles, whose canonical form came back
                // a hydrogen heavier than it went out.
                //
                // A lone `/` or `\` is still a single bond that has been told
                // which way to lean, worth exactly one either way: counting
                // every mark as unsettled gave `Cl/Cl(=O)=N/N=O` and
                // `ClCl(=O)=N/N=O` different hydrogen counts, hence different
                // canonization invariants, hence different canonical forms for
                // one molecule. `sits_in_an_aromatic_ring` is what keeps the
                // two apart.
                if self.has_an_unsettled_bond(index) {
                    return -degrees[index];
                }
                let radicals = self.radical_states().get(index).copied().unwrap_or(0) as i8;
                let spent = self.actual_valency(index) + radicals;
                saturating_valency(
                    self.atomic_numbers()[index],
                    self.get_atom_charge(index),
                    spent,
                )
                .map_or(0, |valence| valence - spent)
            })
            .collect();
        shortfalls
            .iter()
            .enumerate()
            .for_each(|(index, &shortfall)| {
                let atomic_number = self.atomic_numbers()[index];

                if atomic_number == 1 {
                    return;
                }

                let number_of_hydrogens = match valences.get(index).copied().flatten() {
                    // The stated valence counts the bonds already there, so what is
                    // left over is the hydrogen count. A file may state a valence
                    // the bonds already exceed, which leaves nothing to add rather
                    // than something to remove.
                    Some(valence) => (valence as i8 - self.actual_valency(index)).max(0),
                    None => shortfall,
                };

                // A stated valence can ask for more than an atom holds (a
                // molfile allows up to fifteen); the hydrogens stop where its
                // bonds run out.
                let room =
                    crate::atom::BOND_CAPACITY.saturating_sub(self.atom_bonds()[index].len());
                for _ in 0..(number_of_hydrogens.max(0) as usize).min(room) {
                    let atom = Atom::new(1)
                        .with_charge(0)
                        .with_radical(0)
                        .with_bonds([BondTarget::single(index)].into_iter().collect())
                        .with_chiral_class(ChiralClass::None);

                    self.add_atom(atom);
                }
            });
    }

    /// Returns true if the molecule contains explicitly defined hydrogen atoms
    fn has_explicit_hydrogens(&self) -> bool {
        self.atomic_numbers().contains(&1)
    }

    fn get_aromatic_atoms(&self) -> Vec<usize> {
        self.atom_bonds()
            .iter()
            .enumerate()
            .filter_map(|(index, bonds)| {
                if bonds
                    .iter()
                    .any(|bond| bond.bond_order == BondOrder::Aromatic)
                {
                    Some(index)
                } else {
                    None
                }
            })
            .collect()
    }

    fn change_bond_order(&mut self, atom1: usize, atom2: usize, new_order: BondOrder) {
        let bond1 = self.atom_bonds_mut()[atom1]
            .iter()
            .position(|bond| bond.target == atom2)
            .unwrap();
        let bond2 = self.atom_bonds_mut()[atom2]
            .iter()
            .position(|bond| bond.target == atom1)
            .unwrap();
        self.atom_bonds_mut()[atom1][bond1].bond_order = new_order;
        self.atom_bonds_mut()[atom2][bond2].bond_order = new_order.reversed();
    }

    fn get_bond_order(&self, atom1: usize, atom2: usize) -> BondOrder {
        self.atom_bonds()[atom1]
            .iter()
            .find(|bond| bond.target() == atom2)
            .map(|bond| bond.bond_order())
            .unwrap_or(BondOrder::Single)
    }

    /// Whether SMILES represents this atom in its neighbour's bracket H count.
    /// Only a terminal, unlabelled, neutral, nonradical hydrogen on a non-H atom
    /// may fold. The traversal, H counts and stereo ordering share this rule.
    fn hydrogen_folds_into_neighbour(&self, atom: usize) -> bool {
        self.atomic_numbers()[atom] == 1
            && self.get_isotope(atom).is_none()
            && self.charges().get(atom).copied().unwrap_or(0) == 0
            && self.radical_states().get(atom).copied().unwrap_or(0) == 0
            && self.atom_bonds()[atom].len() == 1
            && self.atom_bonds()[atom][0].bond_order() == BondOrder::Single
            && self.atomic_numbers()[self.atom_bonds()[atom][0].target()] != 1
    }

    fn get_all_bonds(&self) -> Vec<Bond> {
        let mut bonds = Vec::new();
        for atom_index in 0..self.len() {
            let Some(atom_bonds) = self.get_atom_bonds(atom_index) else {
                continue;
            };

            for bond in atom_bonds {
                if atom_index < bond.target() {
                    bonds.push(Bond::new(atom_index, bond.target(), bond.bond_order()));
                }
            }
        }
        bonds
    }

    /// Whether the atom is a vertex of the graph canonical labelling works
    /// on: every atom but a hydrogen with at most one bond.
    ///
    /// A terminal hydrogen is counted into its neighbour's invariant and needs
    /// no vertex. A bridging one, as in diborane or the three-bonded `[H]`
    /// a lenient read accepts, joins atoms, and leaving it out lost which atoms
    /// it joined: two different graphs had one canonical form, and the
    /// canonical SMILES of the canonical SMILES was not the canonical SMILES.
    fn is_skeleton_atom(&self, atom: usize) -> bool {
        self.get_atomic_number(atom) != 1
            || self
                .get_atom_bonds(atom)
                .is_some_and(|bonds| bonds.len() >= 2)
    }

    /// The bonds between skeleton atoms (see [`Self::is_skeleton_atom`]).
    fn get_all_skeleton_bonds(&self) -> Vec<Bond> {
        let mut bonds = Vec::new();
        for atom_index in 0..self.len() {
            if !self.is_skeleton_atom(atom_index) {
                continue;
            }
            let Some(atom_bonds) = self.get_atom_bonds(atom_index) else {
                continue;
            };
            for bond in atom_bonds {
                if atom_index < bond.target() && self.is_skeleton_atom(bond.target()) {
                    bonds.push(Bond::new(atom_index, bond.target(), bond.bond_order()));
                }
            }
        }
        bonds
    }

    fn get_all_heavy_atom_bonds(&self) -> Vec<Bond> {
        let mut bonds = Vec::new();
        for atom_index in 0..self.len() {
            if self.get_atomic_number(atom_index) == 1 {
                continue;
            }
            let Some(atom_bonds) = self.get_atom_bonds(atom_index) else {
                continue;
            };

            for bond in atom_bonds {
                if atom_index < bond.target() && self.get_atomic_number(bond.target()) != 1 {
                    bonds.push(Bond::new(atom_index, bond.target(), bond.bond_order()));
                }
            }
        }
        bonds
    }

    /// The atoms and bonds that lie on a ring.
    ///
    /// A bond is on a ring exactly when it is not a *bridge* — when removing
    /// it would not disconnect its two ends — and an atom is on a ring when it
    /// carries such a bond. That equivalence is what makes this exact for
    /// fused and bridged systems, where enumerating cycles is not: the
    /// previous implementation collected a depth-first cycle basis and only
    /// recognised a cycle when the back edge pointed at an atom still on the
    /// current path, so naphthalene lost its two fusion carbons and
    /// bicyclo[2.2.2]octane was reported as having no ring atoms at all.
    ///
    /// This is Tarjan's bridge-finding, iterative so that a large fused
    /// system cannot overflow the stack, and keyed on *edges* rather than
    /// parent atoms so that a doubled bond between the same pair of atoms is
    /// still recognised as a ring.
    fn find_cyclic_bonds_and_atoms(&self) -> (BitSet, BondSet) {
        let mut cyclic_atoms = BitSet::new();
        let mut cyclic_bonds = BondSet::new();
        self.find_cyclic_bonds_and_atoms_into(&mut cyclic_atoms, &mut cyclic_bonds);
        (cyclic_atoms, cyclic_bonds)
    }

    /// Which atoms lie on a cycle, without working out which bonds do.
    ///
    /// The bond set costs a hash insert per ring bond and a caller that only
    /// wants to know whether an atom is in a ring -- the atom invariant of a
    /// circular fingerprint, for one -- pays it for nothing.
    fn cyclic_atoms(&self) -> BitSet {
        let mut cyclic_atoms = BitSet::with_capacity(self.len());
        self.walk_cyclic_bonds(|first, second| {
            cyclic_atoms.insert(first);
            cyclic_atoms.insert(second);
        });
        cyclic_atoms
    }
}

/// The helpers behind [`MoleculeCore`], kept out of the public API.
pub(crate) trait CoreInternals: MoleculeCore {
    /// Whether `atom_index` is one of an aromatic ring's atoms.
    ///
    /// `is_atom_aromatic` asks whether it still has an aromatic bond, and that
    /// misses the atom whose ring bonds *all* carry directional marks -- it has
    /// none left to be recognised by, so its neighbours' bonds were counted as
    /// single, they gained a hydrogen each, and the ring stopped kekulizing.
    /// Two directional bonds on one atom mean it sits in a ring of them; one
    /// directional bond and no aromatic bond is an ordinary substituent and
    /// stays single.
    fn sits_in_an_aromatic_ring(&self, atom_index: usize) -> bool {
        if self.is_atom_aromatic(atom_index) {
            return true;
        }
        // Two marks and an aromatic neighbour along one of them. Both halves
        // are needed: two marks alone is also what a carbon between two
        // stereogenic double bonds looks like, and calling that aromatic gives
        // it a valence it does not have -- 56 perfectly ordinary dienes stopped
        // parsing when the count alone was the test.
        let mut marks = 0usize;
        let mut an_aromatic_neighbour = false;
        for bond in self.atom_bonds()[atom_index].iter() {
            if bond.bond_order() == BondOrder::Up || bond.bond_order() == BondOrder::Down {
                marks += 1;
                an_aromatic_neighbour |= self.is_atom_aromatic(bond.target());
            }
        }
        // And the atom has to be one an aromatic ring could hold: at most three
        // connections, because a fourth leaves no room for the π system.
        // Without that, a phosphorus carrying two marked phenyls --
        // `N=P(/c1ccccc1)(\c2ccccc2)C` -- was read as sitting in an aromatic
        // ring, its two bonds priced at three half-units each, and it came back
        // a hydrogen heavier than it went in. Those bonds join it to two
        // *separate* rings; they are not ring bonds of one.
        marks >= 2 && self.atom_bonds()[atom_index].len() <= 3 && an_aromatic_neighbour
    }

    /// Whether any of `atom_index`'s bonds is one [`MoleculeCore::actual_valency`]
    /// prices above a single bond -- three half-units rather than two.
    ///
    /// That is the question "is this atom's valence settled?", and it has to be
    /// asked exactly the way the pricing asks it. An aromatic bond is the
    /// obvious case. The other is a directional mark between two atoms of an
    /// aromatic ring, which the pricing also charges three half-units for: a
    /// quinoid thiophene written `=c1/s/c(cc1)=` leaves its sulfur no aromatic
    /// bond of its own, both ring bonds having been marked to place the
    /// exocyclic geometry. Priced as a ring atom it measures three; asked for
    /// aromatic bonds it answers none, and the gap between the two readings
    /// became a hydrogen the molecule has no room for.
    fn has_an_unsettled_bond(&self, atom_index: usize) -> bool {
        self.get_atom_bonds(atom_index)
            .unwrap_or_default()
            .iter()
            .any(|bond| match bond.bond_order() {
                BondOrder::Aromatic => true,
                BondOrder::Up | BondOrder::Down => {
                    self.sits_in_an_aromatic_ring(atom_index)
                        && self.sits_in_an_aromatic_ring(bond.target())
                }
                _ => false,
            })
    }

    /// Builds a SMILES traversal tree, recording non-tree edges as closures.
    ///
    /// A depth-first walk visiting each atom's neighbours in index order. It
    /// keeps its own stack of open atoms rather than recursing, so a chain of
    /// any length is walked without running off the thread's stack.
    fn build_smiles_tree(
        &self,
        start_index: usize,
        bond_type: BondOrder,
        parent_index: Option<usize>,
        visited: &mut Vec<bool>,
        ring_closures: &mut Vec<(usize, usize, BondOrder)>,
        traversal_order: &mut Vec<usize>,
    ) -> SmilesTree {
        visited[start_index] = true;
        traversal_order.push(start_index);
        let mut tree = SmilesTree::new(parent_index, start_index, bond_type);
        let sorted_bonds = |index: usize| {
            let mut bonds = self.atom_bonds()[index];
            bonds.sort_by_key(|bond| bond.target());
            bonds
        };
        // Per open atom: its entry in the tree, its bonds, the next to look at.
        let mut stack = vec![(0u32, sorted_bonds(start_index), 0usize)];
        while let Some((entry, bonds, next)) = stack.last_mut() {
            let Some(&neighbor) = bonds.get(*next) else {
                stack.pop();
                continue;
            };
            *next += 1;
            let entry = *entry;
            let current = tree.atom(entry);
            let target = neighbor.target();
            if Some(target) == tree.parent_atom(entry) {
                continue;
            }

            // The tree, bracket counts and stereo ordering must use the same
            // folding rule: every other hydrogen is emitted exactly once.
            if self.hydrogen_folds_into_neighbour(target) {
                continue;
            }

            if visited[target] {
                if target < current {
                    continue;
                }
                ring_closures.push((current, target, neighbor.bond_order()));
            } else {
                visited[target] = true;
                traversal_order.push(target);
                let child = tree.push(entry, target, neighbor.bond_order());
                stack.push((child, sorted_bonds(target), 0));
            }
        }
        tree.finish();
        tree
    }

    /// Depth-first from `start`, appending atoms to `path` as they are first
    /// reached. Keeps its own stack of (atom, next bond) so a long chain does
    /// not run off the thread's stack.
    fn visit_atom_for_path(&self, start: usize, visited: &mut [bool], path: &mut Vec<usize>) {
        visited[start] = true;
        path.push(start);
        let mut stack = vec![(start, 0)];
        while let Some((atom, next)) = stack.last_mut() {
            let Some(bond) = self.atom_bonds()[*atom].get(*next) else {
                stack.pop();
                continue;
            };
            *next += 1;
            let target = bond.target();
            if !visited[target] {
                visited[target] = true;
                path.push(target);
                stack.push((target, 0));
            }
        }
    }

    /// Adds hydrogens to the molecule based on the atom's degree which is defined as as the sum of the valency delta (expected - actual) and the absolute value of the charge and the radical state
    ///
    /// # Examples
    ///
    /// ```text
    /// use oxidane::prelude::*;
    /// let mut molecule = MolecularGraph::from_smiles_single("C").unwrap();
    /// molecule.add_hydrogens();
    /// assert_eq!(molecule.number_of_bonded_element(0, 1), 4);
    /// ```
    /// Writes every semipolar bond one way, whichever way the input drew it.
    ///
    /// A bond between a centre and a terminal oxygen, sulfur, selenium or
    /// nitrogen can be drawn as a double bond or as a charge-separated single
    /// one, `S=O` or `[S+][O-]`. The two are one Lewis structure with its
    /// formal charges counted differently. They are different graphs, and
    /// canonical SMILES keep them apart; the normalized tautomer, the tautomer
    /// key and the parent compound apply this rule first and so give them one
    /// form. One rule, read off the centre's period, picks the form:
    ///
    /// * **Period 2.** Nitrogen has no valence above three, so a neutral
    ///   nitrogen with more bonds than that, and a double or triple bond to a
    ///   terminal partner, is charge-separated: `CN(=O)=O` is the nitro group
    ///   `C[N+](=O)[O-]`, `c1ccn(=O)cc1` the N-oxide, `CN=N#N` the azide
    ///   `CN=[N+]=[N-]`. That is the only reading such a nitrogen has.
    /// * **Period 3 and below.** Phosphorus, arsenic, antimony, sulfur,
    ///   selenium, tellurium, chlorine, bromine and iodine have the higher
    ///   valences, so a positive centre with a single bond to a negative
    ///   terminal partner takes the neutral double bond, one pair at a time
    ///   while the centre is still positive and the element has the valence:
    ///   `C[S+](C)[O-]` is `CS(C)=O`, perchlorate `[O-][Cl+3]([O-])([O-])[O-]`
    ///   is `[O-]Cl(=O)(=O)=O`. That is how both PubChem and this crate's
    ///   valence model write them, and RDKit's clean-up writes the halogens the
    ///   other way, so data from both would otherwise disagree.
    ///
    /// Aromatic centres are left as they are; their bonds are decided by the
    /// ring. Which of several equivalent partners takes the bond does not
    /// matter, the results being isomorphic. Between different partners a
    /// remaining charge goes where the usual ranking of resonance structures
    /// puts it: a terminal chalcogen takes a double bond before a nitrogen,
    /// and otherwise a negative charge stays on the more electronegative atom
    /// (a positive centre folds sulfur before oxygen, a negative one gives
    /// its charge to oxygen before sulfur), then on the heavier isotope. All
    /// of this depends on the atoms alone.
    fn normalize_semipolar_bonds(&mut self) {
        // Two rules share the work: the period rule for terminal partners and
        // [`CoreInternals::fold_charge_separated_bonds`] for the rest (ylides,
        // anionic ends inside the molecule, a cation beside a hypervalent
        // centre), which applies the period rule again wherever a fold leaves
        // it something to do.
        //
        // Every fold needs a charged atom, and the period rule acts only on a
        // hypervalent element or a neutral nitrogen with more than three bonds,
        // so a molecule with neither has nothing to normalize.
        let has_work = (0..self.len()).any(|atom| {
            self.get_atom_charge(atom) != 0
                || matches!(
                    self.get_atomic_number(atom),
                    15 | 16 | 17 | 33 | 34 | 35 | 51 | 52 | 53
                )
                || (self.get_atomic_number(atom) == 7 && self.actual_valency(atom) > 3)
        });
        if !has_work {
            return;
        }
        self.normalize_semipolar_bonds_by_period();
        self.fold_charge_separated_bonds();
    }

    /// Reads a neutral nitrogen with more than three bonds, which no valence
    /// of nitrogen allows, as its charge-separated form: `CN(=O)=O` is the
    /// nitro group `C[N+](=O)[O-]`, `c1ccn(=O)cc1` the N-oxide, `CN=N#N` the
    /// azide `CN=[N+]=[N-]`. One double or triple bond to a terminal partner
    /// is lowered, a chalcogen before a nitrogen, then the lighter element and
    /// isotope. This is the only reading such a nitrogen has, so it repairs
    /// the input rather than choosing between spellings, and readers apply it
    /// alone; the merging of valid spellings is
    /// [`CoreInternals::normalize_semipolar_bonds`].
    fn separate_pentavalent_nitrogen(&mut self) {
        for centre in 0..self.len() {
            if self.get_atomic_number(centre) != 7
                || self.get_atom_charge(centre) != 0
                || self.actual_valency(centre) <= 3
            {
                continue;
            }
            let partner = self.get_atom_bonds(centre).and_then(|bonds| {
                bonds
                    .iter()
                    .filter(|bond| {
                        matches!(bond.bond_order(), BondOrder::Double | BondOrder::Triple)
                            && self.get_atom_charge(bond.target()) == 0
                            && matches!(self.get_atomic_number(bond.target()), 7 | 8 | 16 | 34)
                            && self
                                .get_atom_bonds(bond.target())
                                .is_some_and(|other| other.len() == 1)
                    })
                    .map(|bond| (bond.target(), bond.bond_order()))
                    .min_by_key(|&(target, _)| {
                        (
                            self.get_atomic_number(target) == 7,
                            self.get_atomic_number(target),
                            self.isotopes()
                                .and_then(|isotopes| isotopes.get(target).copied())
                                .unwrap_or(0),
                        )
                    })
            });
            let Some((partner, order)) = partner else {
                continue;
            };
            let lower = if order == BondOrder::Triple {
                BondOrder::Double
            } else {
                BondOrder::Single
            };
            for (first, second) in [(centre, partner), (partner, centre)] {
                if let Some(bonds) = self.get_atom_bonds_mut(first) {
                    for bond in bonds.iter_mut() {
                        if bond.target() == second {
                            bond.bond_order = lower;
                        }
                    }
                }
            }
            self.set_atom_charge(centre, 1);
            self.set_atom_charge(partner, -1);
            mark_nitroxide_radical(self, centre);
        }
    }

    /// The period rule of [`CoreInternals::normalize_semipolar_bonds`].
    fn normalize_semipolar_bonds_by_period(&mut self) {
        let terminal_partner = |molecule: &Self, atom: usize| {
            matches!(molecule.get_atomic_number(atom), 7 | 8 | 16 | 34)
                && molecule
                    .get_atom_bonds(atom)
                    .is_some_and(|bonds| bonds.len() == 1)
        };
        let isotope = |molecule: &Self, atom: usize| {
            molecule
                .isotopes()
                .and_then(|isotopes| isotopes.get(atom).copied())
                .unwrap_or(0)
        };
        let set_order = |molecule: &mut Self, a: usize, b: usize, order: BondOrder| {
            for (first, second) in [(a, b), (b, a)] {
                if let Some(bonds) = molecule.get_atom_bonds_mut(first) {
                    for bond in bonds.iter_mut() {
                        if bond.target() == second {
                            bond.bond_order = order;
                        }
                    }
                }
            }
        };
        // A centre whose bonds alternate between Kekulé structures is left as
        // written: its valence would be read off whichever structure that is.
        let frozen = crate::molecule::pi_system::atoms_with_alternating_bonds(self);
        for centre in 0..self.len() {
            let element = self.get_atomic_number(centre);
            if frozen[centre] {
                continue;
            }
            if element == 7 {
                if self.get_atom_charge(centre) != 0 || self.actual_valency(centre) <= 3 {
                    continue;
                }
                let Some(bonds) = self.get_atom_bonds(centre) else {
                    continue;
                };
                let partner = bonds
                    .iter()
                    .filter(|bond| {
                        matches!(bond.bond_order(), BondOrder::Double | BondOrder::Triple)
                            && self.get_atom_charge(bond.target()) == 0
                            && terminal_partner(self, bond.target())
                    })
                    .map(|bond| (bond.target(), bond.bond_order()))
                    .min_by_key(|&(target, _)| {
                        (
                            // A chalcogen before a nitrogen, as the oxide
                            // before the azide's far end.
                            self.get_atomic_number(target) == 7,
                            self.get_atomic_number(target),
                            isotope(self, target),
                        )
                    });
                if let Some((partner, order)) = partner {
                    let lower = if order == BondOrder::Triple {
                        BondOrder::Double
                    } else {
                        BondOrder::Single
                    };
                    set_order(self, centre, partner, lower);
                    self.set_atom_charge(centre, 1);
                    self.set_atom_charge(partner, -1);
                    mark_nitroxide_radical(self, centre);
                }
                continue;
            }
            let highest = match element {
                15 | 33 | 51 => 5,
                16 | 34 | 52 => 6,
                17 | 35 | 53 => 7,
                _ => continue,
            };
            // Aromatic bonds have no order to move, so an aromatic centre is
            // left until its ring is localized; readers call this after that.
            // A double bond inward whose geometry is stated stays as written:
            // the geometry is read against the centre's other substituents,
            // and a terminal oxygen taking a double bond would leave them.
            // Anywhere else one form is written, in rings and out of them.
            // A pnictogen with a double bond inward is an ylide or a
            // phosphazene, whose charges the tautomer model moves as part of
            // the group: normalizing them here made the normalized tautomer of
            // the normalized tautomer another string (PubChem CID 137242538).
            let pnictogen_ylide = matches!(element, 15 | 33 | 51)
                && self.get_atom_bonds(centre).is_some_and(|bonds| {
                    bonds.iter().any(|bond| {
                        matches!(bond.bond_order(), BondOrder::Double | BondOrder::Triple)
                            && self
                                .get_atom_bonds(bond.target())
                                .is_some_and(|other| other.len() > 1)
                    })
                });
            if self.is_atom_aromatic(centre)
                || self.carries_a_stereo_double_bond_inward(centre)
                || pnictogen_ylide
            {
                continue;
            }
            // A negative centre is the same bookkeeping the other way round:
            // PubChem writes sulfinates `R[S-](=O)=O`, the charge on a sulfur
            // that keeps both double bonds, where other sources write
            // `RS(=O)[O-]`. One pair at a time while the centre is negative,
            // a double bond to a neutral terminal partner becomes single and
            // takes the charge, so the centre ends neutral either way.
            // `[S-]#[O+]` is the sulfoxide with both charges drawn the other
            // way round: lower the triple bond and both charges cancel.
            while self.get_atom_charge(centre) < 0 {
                let Some(bonds) = self.get_atom_bonds(centre) else {
                    break;
                };
                let Some(partner) = bonds
                    .iter()
                    .filter(|bond| {
                        bond.bond_order() == BondOrder::Triple
                            && self.get_atom_charge(bond.target()) > 0
                            && terminal_partner(self, bond.target())
                    })
                    .map(|bond| bond.target())
                    .min_by_key(|&target| (self.get_atomic_number(target), isotope(self, target)))
                else {
                    break;
                };
                set_order(self, centre, partner, BondOrder::Double);
                let charge = self.get_atom_charge(centre);
                self.set_atom_charge(centre, charge + 1);
                let partner_charge = self.get_atom_charge(partner);
                self.set_atom_charge(partner, partner_charge - 1);
            }
            // Only while the centre ends at a valence its element has: `[P-]=O`
            // is a closed-shell anion, and moving its charge to the oxygen
            // left a one-bonded phosphorus.
            let lowered_is_whole = |molecule: &Self| {
                let bonded = molecule.actual_valency(centre) - 1;
                saturating_valency(element, molecule.get_atom_charge(centre) + 1, bonded)
                    == Some(bonded)
            };
            while self.get_atom_charge(centre) < 0 && lowered_is_whole(self) {
                let Some(bonds) = self.get_atom_bonds(centre) else {
                    break;
                };
                let Some(partner) = bonds
                    .iter()
                    .filter(|bond| {
                        bond.bond_order() == BondOrder::Double
                            && self.get_atom_charge(bond.target()) == 0
                            && terminal_partner(self, bond.target())
                    })
                    .map(|bond| bond.target())
                    .min_by_key(|&target| (self.get_atomic_number(target), isotope(self, target)))
                else {
                    break;
                };
                set_order(self, centre, partner, BondOrder::Single);
                let charge = self.get_atom_charge(centre);
                self.set_atom_charge(centre, charge + 1);
                self.set_atom_charge(partner, -1);
            }
            while self.get_atom_charge(centre) > 0 && self.actual_valency(centre) < highest {
                let Some(bonds) = self.get_atom_bonds(centre) else {
                    break;
                };
                let Some(partner) = bonds
                    .iter()
                    .filter(|bond| {
                        bond.bond_order() == BondOrder::Single
                            && self.get_atom_charge(bond.target()) == -1
                            && terminal_partner(self, bond.target())
                    })
                    .map(|bond| bond.target())
                    // A chalcogen before a nitrogen, as at a nitrogen centre:
                    // a sulfonamide anion deposited `S(=O)(=O)[N-]` keeps its
                    // charge on the nitrogen when read charge-separated too.
                    // Among the chalcogens the charge stays on the most
                    // electronegative one, so the heaviest takes the bond:
                    // `C[S+]([O-])[S-]` is `CS(=S)[O-]`.
                    .min_by_key(|&target| {
                        (
                            self.get_atomic_number(target) == 7,
                            std::cmp::Reverse(self.get_atomic_number(target)),
                            isotope(self, target),
                        )
                    })
                else {
                    break;
                };
                set_order(self, centre, partner, BondOrder::Double);
                let charge = self.get_atom_charge(centre);
                self.set_atom_charge(centre, charge - 1);
                self.set_atom_charge(partner, 0);
            }
            // Among terminal partners of one element, the double bonds and
            // the charges are bookkeeping too, and which oxygen of a sulfonate
            // carries the charge is no fact about it. With isotopes it shows:
            // `S(=[18O])(=[18O])[O-]` and `S(=[18O])(=O)[18O-]` are one
            // sulfonate. Give the double bonds to the lightest isotopes, as
            // the partner choice above does.
            for element in [8u8, 16, 34] {
                let Some(bonds) = self.get_atom_bonds(centre) else {
                    break;
                };
                let mut partners: Vec<(usize, bool)> = bonds
                    .iter()
                    .filter(|bond| {
                        self.get_atomic_number(bond.target()) == element
                            && terminal_partner(self, bond.target())
                            && match bond.bond_order() {
                                BondOrder::Double => self.get_atom_charge(bond.target()) == 0,
                                BondOrder::Single => self.get_atom_charge(bond.target()) == -1,
                                _ => false,
                            }
                    })
                    .map(|bond| (bond.target(), bond.bond_order() == BondOrder::Double))
                    .collect();
                let doubles = partners.iter().filter(|&&(_, double)| double).count();
                if doubles == 0 || doubles == partners.len() {
                    continue;
                }
                // Only where the isotopes ask for it. Between partners of one
                // isotope the written assignment stays: at a stereocentre such
                // as `[P@](=[Se])[Se-]` the bond orders tell the two apart,
                // and moving the double bond by atom index inverted the centre
                // under renumbering.
                let mut isotopes: Vec<u16> = partners
                    .iter()
                    .map(|&(atom, _)| isotope(self, atom))
                    .collect();
                isotopes.sort_unstable();
                let mut held: Vec<u16> = partners
                    .iter()
                    .filter(|&&(_, double)| double)
                    .map(|&(atom, _)| isotope(self, atom))
                    .collect();
                held.sort_unstable();
                if held == isotopes[..doubles] {
                    continue;
                }
                partners.sort_by_key(|&(atom, double)| (isotope(self, atom), !double, atom));
                for (rank, &(atom, _)) in partners.iter().enumerate() {
                    let double = rank < doubles;
                    set_order(
                        self,
                        centre,
                        atom,
                        if double {
                            BondOrder::Double
                        } else {
                            BondOrder::Single
                        },
                    );
                    self.set_atom_charge(atom, if double { 0 } else { -1 });
                }
            }
        }
    }

    /// Writes a charge-separated bond to a hypervalent atom of the third
    /// period or below in the form with the fewest formal charges.
    ///
    /// `C[S+](C)[O-]` and `CS(C)=O` are two spellings of dimethyl sulfoxide,
    /// `[O-][Cl+3]([O-])([O-])[O-]` and `[O-]Cl(=O)(=O)=O` two of perchlorate,
    /// `C[P+](C)(C)[CH2-]` and `CP(C)(C)=C` two of one ylide. Both place the
    /// same atoms, hydrogens and electrons, and a key that tells them apart
    /// splits one compound in two. The form kept is the one the usual ranking
    /// of resonance contributors puts first, and the one IUPAC drawing
    /// conventions and InChI use:
    ///
    /// 1. **Fewest formal charges.** A positive atom of P, S, Cl, As, Se, Br,
    ///    Sb, Te or I takes a double bond from as many singly bonded anionic
    ///    neighbours as its charge allows, provided both atoms end at a valence
    ///    their element has. Terminal oxygen, sulfur and selenium partners
    ///    have taken their double bonds in the period rule before this runs;
    ///    of the neighbours left, the most electronegative keeps its charge,
    ///    so a carbanion is folded before an amide nitrogen.
    /// 2. **At equal charge, the positive charge on the less electronegative
    ///    atom.** A cationic nitrogen or oxygen double bonded to a neutral atom
    ///    of that list gives the charge to it: `CP(C)(C)=[NH+]C` is the
    ///    aminophosphonium ion `C[P+](C)(C)NC`.
    ///
    /// The second rule can leave a cation beside an anion, which the first then
    /// folds, so the two run until neither changes anything. Where a centre has
    /// a choice of anions that the molecule does not make, the bonds are written
    /// charge separated, and that is settled before anything is folded. Second-period
    /// atoms are left alone: a nitro group or an N-oxide has no uncharged form,
    /// because nitrogen has no valence of five. Aromatic bonds and atoms with
    /// unpaired electrons are left as drawn.
    ///
    /// ```text
    /// use oxidane::prelude::*;
    ///
    /// let separated = MolecularGraph::from_smiles_single("C[S+](C)[O-]").unwrap();
    /// let folded = MolecularGraph::from_smiles_single("CS(C)=O").unwrap();
    /// assert_eq!(separated.to_canonical_smiles(), folded.to_canonical_smiles());
    /// ```
    fn fold_charge_separated_bonds(&mut self) {
        /// Electrons in the filled valence shell of a main-group atom.
        const OCTET: i8 = 8;
        // Pauling electronegativity order of the anionic ends: fold the least
        // electronegative first, so the charge left behind sits where it is
        // best held.
        fn fold_rank(atomic_number: u8) -> u8 {
            match atomic_number {
                6 => 0,
                15 | 33 => 1,
                34 | 52 => 2,
                16 => 3,
                7 => 4,
                8 => 5,
                _ => u8::MAX,
            }
        }
        let hypervalent =
            |atomic_number: u8| matches!(atomic_number, 15 | 16 | 17 | 33 | 34 | 35 | 51 | 52 | 53);
        // A centre holds a folded bond only above the lowest valence of its
        // element at its charge: the phosphorus of a phosphaalkene `P=C` is at
        // its valence of three and has nothing to unfold.
        let above_lowest_valence = |molecule: &Self, atom: usize| {
            effective_valency(
                molecule.get_atomic_number(atom),
                molecule.get_atom_charge(atom),
            )
            .is_some_and(|lowest| molecule.actual_valency(atom) > lowest)
        };
        // A centre that may exceed the octet is at a valence it can have when
        // the electrons left after its bonds and charge fill whole lone pairs:
        // chlorine bonded seven times, sulfur four or six, phosphorus three or
        // five, and P+ four. It also needs a full octet, which `[S+2]` with two
        // bonds lacks: that atom reads back with two unpaired electrons. The
        // valence table is no help here, because it holds only the lowest
        // valence of a halogen.
        let closed_shell = |atomic_number: u8, charge: i8, bonded: i8| {
            let electrons: i8 = match atomic_number {
                15 | 33 | 51 => 5,
                16 | 34 | 52 => 6,
                _ => 7,
            };
            let lone = electrons - charge - bonded;
            lone >= 0 && lone % 2 == 0 && 2 * bonded + lone >= OCTET
        };
        let at_a_valence = |molecule: &Self, atom: usize, charge: i8, bonded: i8| {
            saturating_valency(molecule.get_atomic_number(atom), charge, bonded) == Some(bonded)
        };
        // A centre with a stereo double bond inward keeps its bonds: its
        // geometry is read against its other substituents, and a terminal
        // anion taking a double bond would join them. Folded, `C/C=[P+](/C)[O-]`
        // read its geometry against the methyl or the oxygen, whichever the
        // atom order put first.
        let plain = |molecule: &Self, atom: usize| {
            molecule.radical_states().get(atom).copied().unwrap_or(0) == 0
                && !molecule.carries_a_stereo_double_bond_inward(atom)
                && molecule.atom_bonds()[atom].iter().all(|bond| {
                    !matches!(
                        bond.bond_order(),
                        BondOrder::Aromatic | BondOrder::Up | BondOrder::Down
                    )
                })
        };
        let set_order = |molecule: &mut Self, first: usize, second: usize, order: BondOrder| {
            for (from, to) in [(first, second), (second, first)] {
                if let Some(bonds) = molecule.get_atom_bonds_mut(from) {
                    for bond in bonds.iter_mut().filter(|bond| bond.target() == to) {
                        bond.bond_order = order;
                    }
                }
            }
        };

        fn only_this_multiple_bond<M: CoreInternals + ?Sized>(
            molecule: &M,
            atom: usize,
            partner: usize,
        ) -> bool {
            // A double bond to a terminal neutral oxygen is the centre's own,
            // as in a sulfonic acid `S(=[OH+])(=O)[O-]`.
            molecule.atom_bonds()[atom].iter().all(|bond| {
                bond.target() == partner
                    || bond.bond_order() == BondOrder::Single
                    || (bond.bond_order() == BondOrder::Double
                        && molecule.get_atomic_number(bond.target()) == 8
                        && molecule.get_atom_charge(bond.target()) == 0
                        && molecule.atom_bonds()[bond.target()].len() == 1)
            })
        }
        // Whether the bond between `a` and `b` closes a ring: `b` is still
        // reached from `a` with the bond taken out.
        fn bond_on_a_ring<M: CoreInternals + ?Sized>(molecule: &M, a: usize, b: usize) -> bool {
            let mut seen = vec![false; molecule.len()];
            let mut stack = vec![a];
            seen[a] = true;
            while let Some(atom) = stack.pop() {
                for bond in molecule.atom_bonds()[atom].iter() {
                    let next = bond.target();
                    if atom == a && next == b {
                        continue;
                    }
                    if next == b {
                        return true;
                    }
                    if !seen[next] {
                        seen[next] = true;
                        stack.push(next);
                    }
                }
            }
            false
        }
        // Anions a positive centre can fold onto, of one rank, are
        // interchangeable only when they are terminal atoms of one element and
        // isotope; otherwise which of them takes the double bond is a choice the
        // molecule does not make.
        let interchangeable = |molecule: &Self, ends: &[usize]| {
            let key = |atom: usize| {
                (
                    molecule.get_atomic_number(atom),
                    molecule
                        .isotopes()
                        .and_then(|isotopes| isotopes.get(atom).copied())
                        .unwrap_or(0),
                )
            };
            ends.windows(2).all(|pair| key(pair[0]) == key(pair[1]))
                && ends
                    .iter()
                    .all(|&end| molecule.atom_bonds()[end].len() == 1)
        };
        let interchangeable_or_single =
            |molecule: &Self, ends: &[usize]| ends.len() == 1 || interchangeable(molecule, ends);
        // An anionic S or Se inside a chain is a hypervalent centre itself, and in
        // a polysulfide `S[S-](=S)=S(=S)=S` the tautomer model moves its charge
        // along the chain. Only a terminal one is the end of a semipolar bond.
        let can_end_a_fold = |molecule: &Self, end: usize| {
            let element = molecule.get_atomic_number(end);
            fold_rank(element) != u8::MAX
                && (!matches!(element, 8 | 16 | 34) || molecule.atom_bonds()[end].len() == 1)
        };
        let eligible_end = |molecule: &Self, end: usize, charge_after: i8, valency_after: i8| {
            can_end_a_fold(molecule, end)
                && plain(molecule, end)
                && at_a_valence(molecule, end, charge_after, valency_after)
        };
        // An anion two positive centres could each fold onto is a choice the
        // molecule does not make either: `[P+][CH-][S+]` folded onto whichever
        // centre came first in the numbering. Such an anion stays charge
        // separated, and a fold onto it already written is undone.
        // Which centres compete is read once before each step, so that the
        // folds of a step do not depend on the order it visits the centres.
        let competing = |molecule: &Self, frozen: &[bool]| -> Vec<bool> {
            (0..molecule.len())
                .map(|atom| {
                    molecule.get_atom_charge(atom) > 0
                        && hypervalent(molecule.get_atomic_number(atom))
                        && plain(molecule, atom)
                        && !frozen[atom]
                })
                .collect()
        };
        let contested = |molecule: &Self, end: usize, centre: usize, competing: &[bool]| {
            molecule.atom_bonds()[end].iter().any(|bond| {
                let other = bond.target();
                other != centre && bond.bond_order() == BondOrder::Single && competing[other]
            })
        };
        // Rule 2. It lowers a bond and leaves a positive centre, so it belongs to
        // the unfolding, and is applied again where a fold makes room for it.
        let move_charge_to_centres = |molecule: &mut Self, frozen: &[bool]| -> bool {
            let mut moves: Vec<(usize, usize)> = Vec::new();
            for cation in 0..molecule.len() {
                if molecule.get_atom_charge(cation) != 1
                    || !matches!(molecule.get_atomic_number(cation), 7 | 8)
                    || !plain(molecule, cation)
                    || frozen[cation]
                    || !at_a_valence(molecule, cation, 0, molecule.actual_valency(cation) - 1)
                {
                    continue;
                }
                // The centre must end at a valence its element has as a cation,
                // as phosphorus does in `C[P+](C)(C)NC`: a terminal `[N+]=S`
                // would leave a one-bonded `[S+]`. And the bond must lie on no
                // ring: in a phosphinine `P=[NH+]` is a Kekulé bond of the
                // aromatic ring, and moving the charge broke the ring's
                // conjugation in one Kekulé structure and not in the other.
                let partner = molecule.atom_bonds()[cation]
                    .iter()
                    .map(|bond| (bond.target(), bond.bond_order()))
                    .find(|&(centre, order)| {
                        order == BondOrder::Double
                            && hypervalent(molecule.get_atomic_number(centre))
                            && !frozen[centre]
                            && molecule.get_atom_charge(centre) == 0
                            && plain(molecule, centre)
                            && at_a_valence(molecule, centre, 1, molecule.actual_valency(centre) - 1)
                            && !bond_on_a_ring(molecule, cation, centre)
                            // Only the one double bond between two otherwise
                            // singly bonded atoms: where either holds another
                            // multiple bond, as in a sulfonimidate
                            // `S(=[O+]C)=[N-]` or a phosphazide, the tautomer
                            // model moves the charges and writes this form.
                            && only_this_multiple_bond(molecule, centre, cation)
                            && only_this_multiple_bond(molecule, cation, centre)
                    });
                if let Some((centre, _)) = partner {
                    moves.push((cation, centre));
                }
            }
            let mut moved = false;
            for (cation, centre) in moves {
                // An earlier move this round may have touched either atom.
                if molecule.get_atom_charge(cation) != 1 || molecule.get_atom_charge(centre) != 0 {
                    continue;
                }
                set_order(molecule, cation, centre, BondOrder::Single);
                molecule.set_atom_charge(cation, 0);
                molecule.set_atom_charge(centre, 1);
                moved = true;
            }
            moved
        };
        // First the bonds that must be charge separated are unfolded, until
        // none is left. Each step lowers the order of a bond and none raises
        // one, so this ends. An unfolding leaves one more positive centre and
        // one more anion, which can only make further folds ambiguous. A swap
        // keeps the charges and the bond orders of a centre, and is allowed
        // once per centre, so it does not keep the loop going either.
        let mut swapped = vec![false; self.len()];
        loop {
            let mut changed = false;
            // Atoms whose bonds alternate between Kekulé structures are left as
            // written; their valence depends on which structure that is.
            let frozen = crate::molecule::pi_system::atoms_with_alternating_bonds(self);

            // A hypervalent centre with an alternating bond is part of a
            // resonance component, and its π bonds into the component are
            // counted on the charge-separated form, which every spelling
            // reaches: a double bond to a terminal N, O, S or Se is written as
            // a single bond to an anion. The classification counts such a
            // centre with its written π bonds, and the terminal bond is forced
            // in every Kekulé structure, so splitting it leaves the centre
            // alternating and the step is not reversed.
            for centre in 0..self.len() {
                if !hypervalent(self.get_atomic_number(centre))
                    || !frozen[centre]
                    || !plain(self, centre)
                    || !above_lowest_valence(self, centre)
                {
                    continue;
                }
                let ends: Vec<usize> = self.atom_bonds()[centre]
                    .iter()
                    .filter(|bond| bond.bond_order() == BondOrder::Double)
                    .map(|bond| bond.target())
                    .filter(|&end| {
                        matches!(self.get_atomic_number(end), 7 | 8 | 16 | 34)
                            && self.atom_bonds()[end].len() == 1
                            && self.get_atom_charge(end) == 0
                            && plain(self, end)
                            && at_a_valence(self, end, -1, self.actual_valency(end) - 1)
                    })
                    .collect();
                for end in ends {
                    let charge = self.get_atom_charge(centre);
                    if !closed_shell(
                        self.get_atomic_number(centre),
                        charge + 1,
                        self.actual_valency(centre) - 1,
                    ) {
                        continue;
                    }
                    set_order(self, centre, end, BondOrder::Single);
                    self.set_atom_charge(end, -1);
                    self.set_atom_charge(centre, charge + 1);
                    changed = true;
                }
            }

            // A fold that could have gone to a non-interchangeable anion of the
            // same rank is undone, so every spelling ends in the one
            // charge-separated form, which Rule 1 then leaves alone.
            // All are chosen before any is undone, because an atom can be the
            // centre of one fold and the end of another.
            let competitors = competing(self, &frozen);
            let mut unfolded: Vec<(usize, usize)> = Vec::new();
            let mut swaps: Vec<(usize, usize, usize)> = Vec::new();
            for centre in 0..self.len() {
                if !hypervalent(self.get_atomic_number(centre))
                    || !plain(self, centre)
                    || frozen[centre]
                {
                    continue;
                }
                // A positive centre at its lowest valence holds no fold yet,
                // but will once it takes another anion's bond. A double bond
                // that would be ambiguous then makes way for that anion now:
                // `[P+]([O-])=C[P+]` is `[P+](=O)[CH-][P+]`.
                let holds_a_fold = above_lowest_valence(self, centre);
                if !holds_a_fold && self.get_atom_charge(centre) <= 0 {
                    continue;
                }
                let anions: Vec<usize> = self.atom_bonds()[centre]
                    .iter()
                    .filter(|bond| bond.bond_order() == BondOrder::Single)
                    .map(|bond| bond.target())
                    .filter(|&end| {
                        self.get_atom_charge(end) < 0
                            && !frozen[end]
                            && eligible_end(
                                self,
                                end,
                                self.get_atom_charge(end) + 1,
                                self.actual_valency(end) + 1,
                            )
                    })
                    .collect();
                let folded: Vec<usize> = self.atom_bonds()[centre]
                    .iter()
                    .filter(|bond| bond.bond_order() == BondOrder::Double)
                    .map(|bond| bond.target())
                    .filter(|&end| {
                        self.get_atom_charge(end) == 0
                            && !frozen[end]
                            && eligible_end(self, end, 0, self.actual_valency(end))
                    })
                    .collect();
                // Where the other anion has the rank of the double bond's end,
                // the two trade places in one step: `C[N-][S+]=N[P+]` is
                // `CN=[S+][N-][P+]`, whose charge no other centre can take.
                let free: Vec<usize> = anions
                    .iter()
                    .copied()
                    .filter(|&end| !contested(self, end, centre, &competitors))
                    .collect();
                if let (false, false, &[end], Some(&anion)) =
                    (holds_a_fold, swapped[centre], &folded[..], free.first())
                    && contested(self, end, centre, &competitors)
                    && free.iter().all(|&other| {
                        fold_rank(self.get_atomic_number(other))
                            == fold_rank(self.get_atomic_number(end))
                    })
                    && interchangeable_or_single(self, &free)
                {
                    swaps.push((centre, end, anion));
                    continue;
                }
                unfolded.extend(
                    folded
                        .iter()
                        .copied()
                        .filter(|&x| {
                            let rank = fold_rank(self.get_atomic_number(x));
                            if !holds_a_fold {
                                return contested(self, x, centre, &competitors)
                                    && anions.iter().any(|&y| {
                                        fold_rank(self.get_atomic_number(y)) != rank
                                            && !contested(self, y, centre, &competitors)
                                    });
                            }
                            contested(self, x, centre, &competitors)
                                || anions.iter().any(|&y| {
                                    fold_rank(self.get_atomic_number(y)) == rank
                                        && !interchangeable(self, &[x, y])
                                })
                        })
                        .map(|end| (centre, end)),
                );
            }
            // A bond between two hypervalent atoms can be chosen from either
            // side: the more electronegative atom takes the negative charge,
            // and between equals the bond stays as written. So does a bond
            // whose end two centres would charge.
            let mut undo: Vec<(usize, usize)> = unfolded
                .iter()
                .copied()
                .filter(|&(centre, end)| {
                    let from_both_sides = unfolded.contains(&(end, centre))
                        && fold_rank(self.get_atomic_number(end))
                            <= fold_rank(self.get_atomic_number(centre));
                    let charged_twice = unfolded
                        .iter()
                        .any(|&(other, shared)| shared == end && other != centre);
                    !from_both_sides && !charged_twice
                })
                .collect();
            // All bonds of a centre are undone together or none is: a centre
            // the whole step would leave without a closed shell keeps its
            // bonds. Keeping them changes what is left at its ends, so the test
            // is repeated until every remaining centre passes. A centre at its
            // lowest valence is exempt: it makes way for an anion that is
            // folded onto it below and closes its shell again.
            loop {
                let failing: Vec<usize> = undo
                    .iter()
                    .map(|&(centre, _)| centre)
                    .filter(|&centre| above_lowest_valence(self, centre))
                    .filter(|&centre| {
                        let given = undo.iter().filter(|&&(from, _)| from == centre).count() as i8;
                        let taken = undo.iter().filter(|&&(_, to)| to == centre).count() as i8;
                        !closed_shell(
                            self.get_atomic_number(centre),
                            self.get_atom_charge(centre) + given - taken,
                            self.actual_valency(centre) - given - taken,
                        )
                    })
                    .collect();
                if failing.is_empty() {
                    break;
                }
                undo.retain(|(centre, _)| !failing.contains(centre));
            }
            for (centre, end) in undo {
                set_order(self, centre, end, BondOrder::Single);
                let end_charge = self.get_atom_charge(end);
                self.set_atom_charge(end, end_charge - 1);
                let charge = self.get_atom_charge(centre);
                self.set_atom_charge(centre, charge + 1);
                changed = true;
            }
            for (centre, end, anion) in swaps {
                set_order(self, centre, end, BondOrder::Single);
                let end_charge = self.get_atom_charge(end);
                self.set_atom_charge(end, end_charge - 1);
                set_order(self, centre, anion, BondOrder::Double);
                let anion_charge = self.get_atom_charge(anion);
                self.set_atom_charge(anion, anion_charge + 1);
                swapped[centre] = true;
                changed = true;
            }

            changed |= move_charge_to_centres(self, &frozen);
            if !changed {
                break;
            }
        }

        // Then bonds are folded, and nothing is unfolded again. Every step
        // lowers, in lexicographic order: the number of five-valent nitrogens;
        // the total |charge|; the positive charge on N and O; the negative
        // charge on hypervalent atoms other than terminal chalcogens; and the
        // isotope masses on the double bonds of a centre. All are bounded
        // below, so this ends too.
        let state = |molecule: &Self| -> (Vec<i8>, Vec<(usize, usize, BondOrder)>) {
            let mut charges = Vec::with_capacity(molecule.len());
            let mut bonds = Vec::new();
            for (atom, atom_bonds) in molecule.atom_bonds().iter().enumerate() {
                charges.push(molecule.get_atom_charge(atom));
                bonds.extend(
                    atom_bonds
                        .iter()
                        .map(|bond| (atom, bond.target(), bond.bond_order())),
                );
            }
            (charges, bonds)
        };
        loop {
            let before = state(self);
            self.normalize_semipolar_bonds_by_period();
            let frozen = crate::molecule::pi_system::atoms_with_alternating_bonds(self);

            // Rule 1: fewest formal charges.
            let competitors = competing(self, &frozen);
            // A fold onto a phosphorus or arsenic makes a bond that can be read
            // from that end as well, as the end's own fold onto the centre. It
            // is refused where that reading would be ambiguous.
            let charges: Vec<i8> = (0..self.len())
                .map(|atom| self.get_atom_charge(atom))
                .collect();
            let ambiguous_from_the_end = |molecule: &Self, centre: usize, end: usize| {
                let element = molecule.get_atomic_number(end);
                if !hypervalent(element)
                    || !effective_valency(element, charges[end] + 1)
                        .is_some_and(|lowest| molecule.actual_valency(end) + 1 > lowest)
                {
                    return false;
                }
                let rank = fold_rank(molecule.get_atomic_number(centre));
                contested(molecule, centre, end, &competitors)
                    || molecule.atom_bonds()[end].iter().any(|bond| {
                        let rival = bond.target();
                        rival != centre
                            && bond.bond_order() == BondOrder::Single
                            && charges[rival] < 0
                            && !frozen[rival]
                            && fold_rank(molecule.get_atomic_number(rival)) == rank
                            && eligible_end(
                                molecule,
                                rival,
                                charges[rival] + 1,
                                molecule.actual_valency(rival) + 1,
                            )
                            && !interchangeable(molecule, &[centre, rival])
                    })
            };
            for centre in 0..self.len() {
                let charge = self.get_atom_charge(centre);
                if charge <= 0
                    || !hypervalent(self.get_atomic_number(centre))
                    || !plain(self, centre)
                    || frozen[centre]
                {
                    continue;
                }
                let mut anions: Vec<usize> = self.atom_bonds()[centre]
                    .iter()
                    .filter(|bond| bond.bond_order() == BondOrder::Single)
                    .map(|bond| bond.target())
                    .filter(|&end| {
                        self.get_atom_charge(end) < 0
                            && can_end_a_fold(self, end)
                            && plain(self, end)
                            && at_a_valence(
                                self,
                                end,
                                self.get_atom_charge(end) + 1,
                                self.actual_valency(end) + 1,
                            )
                    })
                    .collect();
                // A contested anion is never folded, but it remains a choice
                // beside an anion of its own rank, which is therefore not
                // folded either, as a written fold of it is unfolded above.
                let contested_ranks: Vec<u8> = anions
                    .iter()
                    .filter(|&&end| {
                        contested(self, end, centre, &competitors)
                            || ambiguous_from_the_end(self, centre, end)
                    })
                    .map(|&end| fold_rank(self.get_atomic_number(end)))
                    .collect();
                anions.retain(|&end| {
                    !frozen[end]
                        && !contested_ranks.contains(&fold_rank(self.get_atomic_number(end)))
                });
                anions.sort_by_key(|&end| (fold_rank(self.get_atomic_number(end)), end));
                let bonded = self.actual_valency(centre);
                // As many as the charge allows, but only so many that the centre
                // ends at one of its valences.
                let Some(count) = (1..=anions.len().min(charge as usize))
                    .rev()
                    .find(|&count| {
                        closed_shell(
                            self.get_atomic_number(centre),
                            charge - count as i8,
                            bonded + count as i8,
                        )
                    })
                else {
                    continue;
                };
                // The cut between the anions folded and those left must not run
                // through a group of one rank whose members differ.
                if count < anions.len() {
                    let rank = fold_rank(self.get_atomic_number(anions[count - 1]));
                    if fold_rank(self.get_atomic_number(anions[count])) == rank {
                        let group: Vec<usize> = anions
                            .iter()
                            .copied()
                            .filter(|&end| fold_rank(self.get_atomic_number(end)) == rank)
                            .collect();
                        if !interchangeable(self, &group) {
                            continue;
                        }
                    }
                }
                // The fold must not leave a double bond the centre already had
                // ambiguous, as in a diphospholyl ring `[C-][PH+]=C[PH+]`.
                let spoils_another = self.atom_bonds()[centre].iter().any(|bond| {
                    let held = bond.target();
                    bond.bond_order() == BondOrder::Double
                        && self.get_atom_charge(held) == 0
                        && !frozen[held]
                        && eligible_end(self, held, 0, self.actual_valency(held))
                        && (contested(self, held, centre, &competitors)
                            || anions[count..].iter().any(|&left| {
                                fold_rank(self.get_atomic_number(left))
                                    == fold_rank(self.get_atomic_number(held))
                                    && !interchangeable(self, &[held, left])
                            }))
                });
                if spoils_another {
                    continue;
                }
                for &end in &anions[..count] {
                    set_order(self, centre, end, BondOrder::Double);
                    let end_charge = self.get_atom_charge(end);
                    self.set_atom_charge(end, end_charge + 1);
                }
                self.set_atom_charge(centre, charge - count as i8);
            }

            // Rule 1, drawn the other way round: an anionic centre multiply
            // bonded to a cationic nitrogen or oxygen, as in `[S-]#[O+]`, is
            // the same molecule with one bond fewer and no charges. A cation two
            // different centres could each take the charge from, as in
            // `[As-]=[N+]=[I-]`, is a choice the molecule does not make.
            let mut cancelled: Vec<(usize, usize, BondOrder)> = Vec::new();
            for centre in 0..self.len() {
                if self.get_atom_charge(centre) >= 0
                    || !hypervalent(self.get_atomic_number(centre))
                    || !plain(self, centre)
                    || frozen[centre]
                {
                    continue;
                }
                let candidates: Vec<(usize, BondOrder)> = self.atom_bonds()[centre]
                    .iter()
                    .map(|bond| (bond.target(), bond.bond_order()))
                    .filter(|&(end, order)| {
                        matches!(order, BondOrder::Double | BondOrder::Triple)
                            && matches!(self.get_atomic_number(end), 7 | 8)
                            && self.get_atom_charge(end) > 0
                            && !frozen[end]
                            && plain(self, end)
                            && at_a_valence(
                                self,
                                end,
                                self.get_atom_charge(end) - 1,
                                self.actual_valency(end) - 1,
                            )
                    })
                    .collect();
                // Several partners that are not interchangeable leave a choice
                // the molecule does not make; the centre is left as written.
                let ends: Vec<usize> = candidates.iter().map(|&(end, _)| end).collect();
                if candidates.len() > 1
                    && !(interchangeable(self, &ends)
                        && candidates
                            .iter()
                            .all(|&(_, order)| order == candidates[0].1))
                {
                    continue;
                }
                let Some(&(end, order)) = candidates.first() else {
                    continue;
                };
                let charge = self.get_atom_charge(centre);
                if !closed_shell(
                    self.get_atomic_number(centre),
                    charge + 1,
                    self.actual_valency(centre) - 1,
                ) {
                    continue;
                }
                cancelled.push((centre, end, order));
            }
            for (index, &(centre, end, order)) in cancelled.iter().enumerate() {
                let mut rivals = cancelled
                    .iter()
                    .enumerate()
                    .filter(|&(other, &(_, shared, _))| other != index && shared == end)
                    .map(|(other, &(rival, ..))| (other, rival));
                // Of interchangeable centres the first one takes the charge.
                if rivals
                    .any(|(other, rival)| other < index || !interchangeable(self, &[centre, rival]))
                {
                    continue;
                }
                let lower = if order == BondOrder::Triple {
                    BondOrder::Double
                } else {
                    BondOrder::Single
                };
                set_order(self, centre, end, lower);
                let charge = self.get_atom_charge(centre);
                self.set_atom_charge(centre, charge + 1);
                let end_charge = self.get_atom_charge(end);
                self.set_atom_charge(end, end_charge - 1);
            }

            // Rule 2: the positive charge on the less electronegative atom.
            move_charge_to_centres(self, &frozen);

            if state(self) == before {
                break;
            }
        }
    }

    /// Rewrites as a dative bond each bond to a metal that leaves a
    /// non-metal over its valence.
    ///
    /// Porphyrins, corrins and other chelates are drawn, in molfiles above
    /// all, with every nitrogen bonded to the metal by a plain single bond.
    /// Two of a porphyrin's four nitrogens then carry four bonds, which no
    /// neutral nitrogen has; the other two, three. The four-bonded ones are
    /// lending their lone pair, and a dative bond from the nitrogen to the
    /// metal says exactly that, with every atom at a valence it can have.
    /// This is RDKit's `cleanupOrganometallics`, and it is not a guess: a
    /// neutral four-bonded nitrogen beside a metal has no other reading.
    ///
    /// A donor is N, P, As, O, S, Se or a halogen whose valence, its formal
    /// charge allowed for, is none its element has; its bonds to metals are
    /// made dative, the heaviest metal first, until it has one. An atom no
    /// number of them would bring to an allowed valence is left as drawn.
    ///
    /// An atom written aromatic is left to
    /// [`CoreInternals::aromatic_dative_bonds_to_metals`]: its valence is not
    /// a whole number until the ring is kekulized, and the pyrrole-type
    /// nitrogens of a porphyrin, which bond to the metal, round to the same
    /// count as the pyridine-type ones, which lend it a pair.
    ///
    /// ```
    /// use oxidane::prelude::*;
    ///
    /// // Pyridine bonded to silver by a single bond: read as it donates.
    /// let mol = MolecularGraph::from_smiles_single("C1=CC=N([Ag+])C=C1").unwrap();
    /// assert_eq!(mol.get_bond_order(3, 4), BondOrder::Coordinate);
    /// ```
    fn dative_bonds_to_metals(&mut self) -> Vec<usize> {
        let mut changes: Vec<(usize, usize)> = Vec::new();
        for atom in 0..self.len() {
            let atomic_number = self.get_atomic_number(atom);
            // An atom written aromatic is decided by kekulization, also when
            // its ring bonds carry `/` marks rather than aromatic orders: a
            // chlorin tin complex whose `n` sat between two marks lost its
            // covalent N-Sn bond and its Kekulé structure (PubChem CID
            // 169322127).
            if !matches!(atomic_number, 7 | 8 | 9 | 15 | 16 | 17 | 33 | 34 | 35 | 53)
                || self.has_an_unsettled_bond(atom)
            {
                continue;
            }
            let Some(valences) = atomic_number.valencies() else {
                continue;
            };
            let shift = charge_valency_shift(atomic_number, self.get_atom_charge(atom));
            let allowed: Vec<i8> = valences.map(|valence| valence + shift).collect();
            let mut valence = self.actual_valency(atom);
            if allowed.contains(&valence) {
                continue;
            }
            let mut metals: Vec<usize> = self.atom_bonds()[atom]
                .iter()
                .filter(|bond| bond.bond_order() == BondOrder::Single)
                .map(|bond| bond.target())
                .filter(|&target| is_metal(self.get_atomic_number(target)))
                .collect();
            metals.sort_by_key(|&metal| (std::cmp::Reverse(self.get_atomic_number(metal)), metal));
            let mut chosen = Vec::new();
            for metal in metals {
                if allowed.contains(&valence) {
                    break;
                }
                chosen.push(metal);
                valence -= 1;
            }
            if allowed.contains(&valence) {
                changes.extend(chosen.into_iter().map(|metal| (atom, metal)));
            }
        }
        let mut donors: Vec<usize> = changes.iter().map(|&(donor, _)| donor).collect();
        donors.dedup();
        for (donor, metal) in changes {
            for (first, second, order) in [
                (donor, metal, BondOrder::Coordinate),
                (metal, donor, BondOrder::CoordinateIn),
            ] {
                if let Some(bonds) = self.get_atom_bonds_mut(first) {
                    for bond in bonds.iter_mut() {
                        if bond.target() == second {
                            bond.bond_order = order;
                        }
                    }
                }
            }
        }
        donors
    }

    /// Rewrites as dative the single bonds from aromatic N, P, O, S and Se to
    /// metals, and says whether there were any.
    ///
    /// For a reader whose aromatic rings will not kekulize as drawn: pyridine
    /// bonded to silver, `c1ccn([Ag+])cc1`, has no Kekulé structure while the
    /// nitrogen spends a bond on the silver, and one once it lends the silver
    /// its lone pair instead. The reader keeps the rewrite only if the ring
    /// then kekulizes.
    fn aromatic_dative_bonds_to_metals(&mut self) -> bool {
        let mut changes: Vec<(usize, usize)> = Vec::new();
        for atom in 0..self.len() {
            if !matches!(self.get_atomic_number(atom), 7 | 8 | 15 | 16 | 34)
                || !self.atom_bonds()[atom]
                    .iter()
                    .any(|bond| bond.bond_order() == BondOrder::Aromatic)
            {
                continue;
            }
            for bond in self.atom_bonds()[atom].iter() {
                if bond.bond_order() == BondOrder::Single
                    && is_metal(self.get_atomic_number(bond.target()))
                {
                    changes.push((atom, bond.target()));
                }
            }
        }
        for &(donor, metal) in &changes {
            for (first, second, order) in [
                (donor, metal, BondOrder::Coordinate),
                (metal, donor, BondOrder::CoordinateIn),
            ] {
                if let Some(bonds) = self.get_atom_bonds_mut(first) {
                    for bond in bonds.iter_mut() {
                        if bond.target() == second {
                            bond.bond_order = order;
                        }
                    }
                }
            }
        }
        !changes.is_empty()
    }

    /// Whether `atom` has a double bond with stated geometry to a partner
    /// that is not terminal.
    fn carries_a_stereo_double_bond_inward(&self, atom: usize) -> bool {
        let geometric = |x: usize| {
            matches!(
                self.get_chiral_class(x),
                ChiralClass::CisTransClockwise | ChiralClass::CisTransCounterclockwise
            )
        };
        geometric(atom)
            && self.get_atom_bonds(atom).is_some_and(|bonds| {
                bonds.iter().any(|bond| {
                    bond.bond_order() == BondOrder::Double
                        && geometric(bond.target())
                        && self
                            .get_atom_bonds(bond.target())
                            .is_some_and(|other| other.len() > 1)
                })
            })
    }

    fn check_for_metal_center(&self, system: &BitSet) -> bool {
        system.iter().any(|atom_idx| {
            let atomic_number = self.atomic_numbers()[atom_idx];
            // Transition metals: 21-30, 39-48, 57-80, 89-112
            matches!(atomic_number,
                21..=30 | 39..=48 | 57..=80 | 89..=112
            )
        })
    }

    fn add_aromatic_bonds(&mut self) {
        for atom_idx in 0..self.len() {
            let is_atom_aromatic = self.is_atom_aromatic(atom_idx);
            if !is_atom_aromatic {
                continue;
            }

            let bonds = self.get_atom_bonds(atom_idx).unwrap_or_default().to_vec();

            for neighbor_idx in bonds {
                let is_neighbor_aromatic = self.is_atom_aromatic(neighbor_idx.target());
                if !is_neighbor_aromatic || neighbor_idx.bond_order() == BondOrder::Aromatic {
                    continue;
                }
                self.change_bond_order(atom_idx, neighbor_idx.target(), BondOrder::Aromatic);
            }
        }
    }

    /// Computes the fundamental cycles of the molecule using a spanning tree approach.
    ///
    /// # Returns
    /// A vector of cycles, where each cycle is represented as a BitSet.
    ///
    /// # Example
    /// ```text
    /// use oxidane::prelude::*;
    /// let molecule = MolecularGraph::from_smiles("C1CC1").unwrap();
    /// let molecule = molecule.first().unwrap();
    /// let cycles = molecule.compute_fundamental_cycles();
    /// assert_eq!(cycles.len(), 1); // One fundamental cycle for cyclopropane
    /// ```
    fn compute_fundamental_cycles(&self) -> FxHashSet<BitSet> {
        #[derive(Debug, Clone)]
        struct TreeNode {
            parent: Option<usize>,
        }

        let num_atoms = self.len();
        let mut fundamental_cycles = FxHashSet::default();

        // Early return for molecules too small to have cycles
        if num_atoms < 3 {
            return fundamental_cycles;
        }

        let mut tree = Vec::with_capacity(num_atoms);
        for _ in 0..num_atoms {
            tree.push(TreeNode { parent: None });
        }

        // Pre-allocate data structures
        let mut remaining_bonds = self.get_edges();
        let mut node_stack = Vec::with_capacity(num_atoms);
        node_stack.push(0);

        // Pre-allocate paths for reuse
        let mut cycle = Vec::with_capacity(num_atoms);
        let mut other_path = Vec::with_capacity(num_atoms);

        while let Some(current_node) = node_stack.pop() {
            let mut i = 0;
            while i < remaining_bonds.len() {
                let (atom1, atom2) = remaining_bonds[i];

                // More efficient node matching
                let other_node = if atom1 == current_node {
                    atom2
                } else if atom2 == current_node {
                    atom1
                } else {
                    i += 1;
                    continue;
                };

                if tree[other_node].parent.is_some() {
                    // Found a fundamental cycle
                    cycle.clear();
                    other_path.clear();

                    // Trace paths to root more efficiently
                    let mut node = current_node;
                    while let Some(parent) = tree[node].parent {
                        cycle.push(node);
                        node = parent;
                    }
                    cycle.push(node);

                    let mut node = other_node;
                    while let Some(parent) = tree[node].parent {
                        other_path.push(node);
                        node = parent;
                    }
                    other_path.push(node);

                    let mut common_ancestor = None;
                    for (i, &n1) in cycle.iter().enumerate() {
                        if let Some(j) = other_path.iter().position(|&n2| n1 == n2) {
                            common_ancestor = Some((i, j));
                            break;
                        }
                    }

                    if let Some((i, j)) = common_ancestor {
                        let mut fundamental_cycle = BitSet::with_capacity(num_atoms);
                        for &atom in &cycle[..=i] {
                            fundamental_cycle.insert(atom);
                        }
                        for &atom in other_path[..j].iter().rev() {
                            fundamental_cycle.insert(atom);
                        }

                        // Only add if it's a new unique cycle
                        if !fundamental_cycles.contains(&fundamental_cycle) {
                            fundamental_cycles.insert(fundamental_cycle);
                        }
                    }
                } else {
                    tree[other_node].parent = Some(current_node);
                    node_stack.push(other_node);
                }

                remaining_bonds.swap_remove(i);
            }
        }

        fundamental_cycles
    }

    /// Enumerates possible cycles by combining fundamental cycles that share at least two atoms.
    ///
    /// This is a simplified approach that combines cycles when they share at least two atoms
    /// and are not identical. This avoids the computational complexity of checking all possible
    /// combinations while still finding most relevant cycles.
    ///
    /// # Returns
    /// A vector of BitSets, where each BitSet represents a unique cycle.
    ///
    /// # Example
    /// ```text
    /// use oxidane::prelude::*;
    /// let molecule = MolecularGraph::from_smiles("c1ccc2ccccc2c1").unwrap(); // naphthalene
    /// let molecule = molecule.first().unwrap();
    /// let cycles = molecule.enumerate_possible_cycles();
    /// println!("{:?}", molecule.compute_fundamental_cycles());
    /// println!("{:?}", cycles);
    /// assert!(cycles.len() >= 3); // Should find at least 3 cycles (2 6-membered rings + 10-membered perimeter)
    /// ```
    fn enumerate_possible_cycles(&self) -> Vec<BitSet> {
        let fundamental_cycles = self.compute_fundamental_cycles();
        if fundamental_cycles.len() < 2 {
            return fundamental_cycles.into_iter().collect();
        }

        let mut all_cycles = fundamental_cycles;
        let mut cycles_vec: Vec<BitSet> = all_cycles.iter().cloned().collect();
        let mut i = 0;
        while i < cycles_vec.len() {
            let mut j = 0;
            while j < cycles_vec.len() {
                let shared_atoms = cycles_vec[i].intersection(&cycles_vec[j]);

                // If cycles share at least 2 atoms and aren't identical
                if shared_atoms.into_iter().sum::<usize>() >= 2 {
                    let new_cycle = cycles_vec[i].union(&cycles_vec[j]).collect::<BitSet>();

                    // Only add if it forms a valid cycle and isn't already present
                    if !all_cycles.contains(&new_cycle) {
                        all_cycles.insert(new_cycle.clone());
                        cycles_vec.push(new_cycle);
                    }
                }
                j += 1;
            }
            i += 1;
        }

        cycles_vec.into_iter().collect()
    }

    /// [`MoleculeCore::find_cyclic_bonds_and_atoms`] writing into buffers the
    /// caller owns, so a caller that does this for molecule after molecule can
    /// keep the allocations instead of making a fresh pair each time.
    fn find_cyclic_bonds_and_atoms_into(
        &self,
        cyclic_atoms: &mut BitSet,
        cyclic_bonds: &mut BondSet,
    ) {
        cyclic_atoms.clear();
        cyclic_bonds.clear();
        self.walk_cyclic_bonds(|first, second| {
            cyclic_bonds.insert(order_tuple(first, second));
            cyclic_atoms.insert(first);
            cyclic_atoms.insert(second);
        });
    }

    /// Calls `visit` once for every bond that lies on a cycle.
    ///
    /// Everything asked about rings comes from here, and what each caller wants
    /// out of it differs: perception needs the bonds in a set it can look up,
    /// a fingerprint's atom invariant needs only whether an atom was named at
    /// all. Handing the bonds over one at a time lets each build what it needs
    /// and nothing else.
    fn walk_cyclic_bonds<F: FnMut(usize, usize)>(&self, mut visit: F) {
        let atom_count = self.len();
        if atom_count == 0 {
            return;
        }

        // Peel off everything that cannot possibly lie on a cycle before
        // looking for one. A vertex of degree one is on no cycle, and removing
        // it can leave its neighbour with degree one in turn, so this strips
        // whole side chains and every hydrogen; what remains is the 2-core.
        //
        // It matters because the bridge search below is O(V+E) with a stack
        // frame and three arrays per vertex, and in a drug-sized molecule
        // roughly half the atoms are hydrogens and two thirds are not in any
        // ring. Peeling is one pass over the degrees plus one queue.
        let mut degree = vec![0u32; atom_count];
        for atom in 0..atom_count {
            let Some(bonds) = self.get_atom_bonds(atom) else {
                continue;
            };
            degree[atom] = bonds
                .iter()
                .filter(|bond| bond.target() < atom_count)
                .count() as u32;
        }
        let mut peeled: Vec<usize> = (0..atom_count).filter(|&a| degree[a] <= 1).collect();
        while let Some(atom) = peeled.pop() {
            degree[atom] = 0;
            let Some(bonds) = self.get_atom_bonds(atom) else {
                continue;
            };
            for bond in bonds {
                let target = bond.target();
                if target < atom_count && degree[target] > 0 {
                    degree[target] -= 1;
                    if degree[target] == 1 {
                        peeled.push(target);
                    }
                }
            }
        }

        // Each bond once, with an identity, plus adjacency that names it. Held
        // as one array with an index of where each atom's neighbours start,
        // rather than as a vector per atom: after peeling, every atom still
        // standing has neighbours, so a vector per atom is a heap allocation
        // per ring atom and this is called once for every molecule parsed.
        let mut edges: Vec<(usize, usize)> = Vec::new();
        let mut neighbour_start = vec![0u32; atom_count + 1];
        for atom in 0..atom_count {
            if degree[atom] == 0 {
                continue;
            }
            let Some(bonds) = self.get_atom_bonds(atom) else {
                continue;
            };
            for bond in bonds {
                let target = bond.target();
                if atom < target && target < atom_count && degree[target] > 0 {
                    edges.push((atom, target));
                    neighbour_start[atom] += 1;
                    neighbour_start[target] += 1;
                }
            }
        }
        let mut running = 0u32;
        for start in neighbour_start.iter_mut() {
            let count = *start;
            *start = running;
            running += count;
        }
        let mut cursor = neighbour_start.clone();
        let mut adjacency: Vec<(usize, usize)> = vec![(0, 0); running as usize];
        for (edge_id, &(first, second)) in edges.iter().enumerate() {
            adjacency[cursor[first] as usize] = (second, edge_id);
            cursor[first] += 1;
            adjacency[cursor[second] as usize] = (first, edge_id);
            cursor[second] += 1;
        }

        let mut discovery = vec![usize::MAX; atom_count];
        let mut low = vec![usize::MAX; atom_count];
        let mut is_bridge = vec![false; edges.len()];
        let mut timer = 0usize;
        // (atom, the edge it was entered by, index of the next neighbour)
        let mut stack: Vec<(usize, usize, usize)> = Vec::new();

        for start in 0..atom_count {
            if discovery[start] != usize::MAX {
                continue;
            }
            discovery[start] = timer;
            low[start] = timer;
            timer += 1;
            stack.push((start, usize::MAX, 0));

            while let Some(&(atom, entered_by, cursor)) = stack.last() {
                let neighbours =
                    &adjacency[neighbour_start[atom] as usize..neighbour_start[atom + 1] as usize];
                if cursor < neighbours.len() {
                    if let Some(top) = stack.last_mut() {
                        top.2 += 1;
                    }
                    let (neighbour, edge_id) = neighbours[cursor];
                    // Step over the edge we arrived on, but only that one: a
                    // second, parallel bond back to the same atom is a ring.
                    if edge_id == entered_by {
                        continue;
                    }
                    if discovery[neighbour] == usize::MAX {
                        discovery[neighbour] = timer;
                        low[neighbour] = timer;
                        timer += 1;
                        stack.push((neighbour, edge_id, 0));
                    } else {
                        low[atom] = low[atom].min(discovery[neighbour]);
                    }
                } else {
                    stack.pop();
                    if let Some(&(parent, _, _)) = stack.last() {
                        low[parent] = low[parent].min(low[atom]);
                        // Nothing below `atom` reaches back past `parent`, so
                        // the edge between them is the only connection.
                        if low[atom] > discovery[parent] {
                            is_bridge[entered_by] = true;
                        }
                    }
                }
            }
        }

        for (edge_id, &(first, second)) in edges.iter().enumerate() {
            if !is_bridge[edge_id] {
                visit(first, second);
            }
        }
    }
}

impl<M: MoleculeCore + ?Sized> CoreInternals for M {}

// Converts a cycle (represented as a Vec<usize>) to a BitSet for efficient comparison
///
/// # Arguments
/// * `cycle` - Vector of atom indices representing a cycle
///
/// # Returns
/// A BitSet where each set bit represents the presence of an atom in the cycle
///
/// # Example
/// ```
/// use oxidane::molecule::base::cycle_to_bitset;
///
/// let cycle = vec![0, 2, 4];
/// let bitset = cycle_to_bitset(&cycle);
/// assert_eq!(bitset.len(), 3);
/// assert!(bitset.contains(0));
/// assert!(bitset.contains(2));
/// assert!(bitset.contains(4));
/// ```
pub fn cycle_to_bitset(cycle: &[usize]) -> BitSet {
    let mut bitset = BitSet::new();
    for &atom_idx in cycle {
        bitset.insert(atom_idx);
    }
    bitset
}

/// Converts a list of cycles to a vector of BitSets for efficient comparison
///
/// # Returns
/// A vector of BitSets, each representing a cycle in the molecule
/// Gives a nitrogen that was just charge-separated its unpaired electron if it
/// has three bonds left: `CN(C)=O` with its four bonds is the nitroxide
/// radical `C[N+](C)[O-]`, one electron short of the four bonds of N+.
fn mark_nitroxide_radical<M: MoleculeCore + ?Sized>(molecule: &mut M, centre: usize) {
    const BONDS_OF_A_NITROGEN_CATION: i8 = 4;
    if molecule.actual_valency(centre) == BONDS_OF_A_NITROGEN_CATION - 1
        && !molecule.is_atom_radical(centre)
    {
        molecule.set_atom_radical_state(centre, 1);
    }
}

/// The metals, for reading a bond to one as dative: the alkali and
/// alkaline-earth metals, aluminium, the transition metals, the lanthanides
/// and actinides, and the post-transition metals gallium to bismuth. The
/// metalloids (B, Si, Ge, As, Sb, Te) are not among them.
pub(crate) fn is_metal(atomic_number: u8) -> bool {
    matches!(
        atomic_number,
        3 | 4 | 11 | 12 | 13 | 19..=31 | 37..=50 | 55..=83 | 87..=103
    )
}

/// How a formal charge changes the number of bonds an element forms.
///
/// A charge is not simply "one bond fewer": which way it goes depends on where
/// the element sits in the periodic table, because the charge either spends an
/// electron from a lone pair or fills an empty orbital.
///
/// - Nitrogen and beyond have lone pairs to spend, so a positive charge buys a
///   bond and a negative one costs it: ammonium is tetravalent, the amide
///   anion divalent, hydroxide monovalent.
/// - Boron's group has an empty orbital instead, so the signs reverse:
///   borohydride is tetravalent.
/// - Carbon's group has neither, so either sign costs a bond — the
///   carbocation and the carbanion are both trivalent.
/// - Anything else, metals in particular, forms no bonds to satisfy here; a
///   naive `+ charge` would turn `[Na+]` into `[NaH2+]`.
#[inline]
pub(crate) fn charge_valency_shift(atomic_number: u8, charge: i8) -> i8 {
    // The overwhelmingly common case, and the answer is zero for every branch
    // below, so it is worth not reaching them.
    if charge == 0 {
        return 0;
    }
    match atomic_number {
        // B, Al, Ga, In, Tl
        5 | 13 | 31 | 49 | 81 => -charge,
        // C, Si, Ge, Sn, Pb
        6 | 14 | 32 | 50 | 82 => -charge.abs(),
        // N, P, As, Sb, Bi; O, S, Se, Te, Po; F, Cl, Br, I, At. A charged atom
        // takes the valence of the element it is isoelectronic with: N+ that
        // of carbon, O+ that of nitrogen. Valence rises with the charge until
        // four valence electrons are left, as in carbon, and falls after: N2+
        // and O3+ are boron-like and three-valent, S3+ aluminium-like.
        7 | 15 | 33 | 51 | 83 => group_15_to_17_shift(5, charge),
        8 | 16 | 34 | 52 | 84 => group_15_to_17_shift(6, charge),
        9 | 17 | 35 | 53 | 85 => group_15_to_17_shift(7, charge),
        _ => -charge.abs(),
    }
}

/// The shift for an element with `electrons` valence electrons, whose lowest
/// valence is `8 - electrons`: up by the charge while at least four electrons
/// are left, then down to the number that are.
fn group_15_to_17_shift(electrons: i8, charge: i8) -> i8 {
    let left = electrons - charge;
    if left >= 4 {
        charge
    } else {
        left - (8 - electrons)
    }
}

/// The valence a bare atom settles on once it already carries `bonded` bonds'
/// worth of them: the smallest of the element's normal valences that is at
/// least `bonded`.
///
/// This is the rule every other toolkit fills a bare atom's hydrogens by, and
/// it differs from [`effective_valency`] exactly where an element has more than
/// one normal valence and the bonds have already passed the first: a sulfur
/// with three bonds is read as taking one hydrogen, not none, because sulfur's
/// valences are 2, 4 and 6 and three bonds have outgrown the first. Writing
/// such an atom bare therefore hands back a different molecule, whatever this
/// crate's own reader would have made of it.
///
/// `None` when the bonds exceed every valence the element has, and for the
/// elements with no valence entry at all.
pub(crate) fn saturating_valency(atomic_number: u8, charge: i8, bonded: i8) -> Option<i8> {
    use chemistry_consts::ElementProperties;
    let shift = charge_valency_shift(atomic_number, charge);
    atomic_number
        .valencies()?
        // A negative entry is an ionic charge rather than a covalent valence.
        .filter(|valency| *valency > 0)
        .map(|valency| valency + shift)
        .find(|valency| *valency >= bonded)
}

/// The number of bonds an atom of this element and charge is expected to form.
#[inline]
pub(crate) fn effective_valency(atomic_number: u8, charge: i8) -> Option<i8> {
    use chemistry_consts::ElementProperties;
    Some(atomic_number.valencies()?.next()? + charge_valency_shift(atomic_number, charge))
}

pub fn cycles_to_bitsets(cycles: &[Vec<usize>]) -> Vec<BitSet> {
    cycles.iter().map(|cycle| cycle_to_bitset(cycle)).collect()
}
