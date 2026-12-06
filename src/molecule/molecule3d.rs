use crate::molecule::base::CoreInternals;
use crate::inline_vec::InlineVec;
use crate::int_map::{IntMap, IntSet};
use crate::molecule::bond::Bonds;
use crate::{
    atom::{Atom, BOND_CAPACITY, XYZParserError},
    consts::BOND_TOLERANCE,
    molecule::chirality::ChiralClass,
    molecule::{
        bond::{BondAngle, BondOrder, BondTarget},
        traits::*,
        utils::{decrease_bond, reconstruct_path, update_degrees},
    },
    prelude::*,
    vector::Vector3D,
};
use chemistry_consts::ElementProperties;
use rayon::prelude::*;
use super::neighbor_grid::NeighborGrid;

use std::{
    collections::VecDeque,
    default::Default,
    fs::File,
    io::{self, BufRead},
    path::Path,
};

impl ToSMILES for Molecule3D {}
impl MoleculeChirality for Molecule3D {}
impl MoleculeGraph for Molecule3D {}
impl MoleculeExperimental for Molecule3D {}
impl MoleculeAromaticity for Molecule3D {}
impl Molecule for Molecule3D {}
impl Embed3D for Molecule3D {}

#[derive(Debug, Default, Clone)]
pub struct Molecule3D {
    pub atomic_numbers: Vec<u8>,
    pub atom_classes: Option<Vec<usize>>,
    pub charges: Vec<i8>,
    pub chiral_classes: Option<Vec<ChiralClass>>,
    pub isotopes: Option<Vec<u16>>,
    pub positions: Vec<Vector3D>,
    pub radical_states: Vec<u8>,
    pub atom_bonds: Vec<Bonds>,
}

impl Molecule3D {
    /// The same molecule without its coordinates.
    ///
    /// Everything that is a property of the constitution comes across; the
    /// positions do not, and neither do partial charges, which a
    /// [`Molecule3D`] does not carry. Useful wherever an interface asks for a
    /// [`MolecularGraph`] -- substructure matching, canonization, every
    /// fingerprint -- while the conformer is kept alongside.
    pub fn to_graph(&self) -> MolecularGraph {
        MolecularGraph::from_parts(
            self.atomic_numbers.clone(),
            self.atom_classes.clone(),
            self.charges.clone(),
            self.chiral_classes.clone(),
            self.isotopes.clone(),
            None,
            self.radical_states.clone(),
            self.atom_bonds.clone(),
        )
    }

    pub fn atom_bonds_mut(&mut self, atom_index: usize) -> &mut Bonds {
        &mut self.atom_bonds[atom_index]
    }

    pub fn class_of_atom(&self, atom_index: usize) -> usize {
        if let Some(classes) = self.atom_classes() {
            *classes.get(atom_index).unwrap_or(&0)
        } else {
            0
        }
    }

    pub fn get_charge(&self, atom_index: usize) -> i8 {
        self.charges.get(atom_index).copied().unwrap_or(0)
    }

    pub fn get_isotope(&self, atom_index: usize) -> Option<u16> {
        let Some(isotopes) = &self.isotopes else {
            return None;
        };
        isotopes.get(atom_index).copied()
    }

    pub fn get_chiral_class(&self, atom_index: usize) -> ChiralClass {
        self.chiral_classes
            .as_ref()
            .and_then(|chirals| chirals.get(atom_index).copied())
            .unwrap_or(ChiralClass::None)
    }

    pub fn atom_charge_mut(&mut self, atom_index: usize) -> &mut i8 {
        &mut self.charges[atom_index]
    }

    pub fn is_atom_radical(&self, atom_index: usize) -> bool {
        self.radical_states
            .get(atom_index)
            .is_some_and(|&state| state > 0)
    }

    /// Returns a reference to the outgoing bonds of all atoms in the molecule.
    pub fn atom_bonds(&self) -> &Vec<Bonds> {
        &self.atom_bonds
    }
    /// Loads molecules from an XYZ format file.
    ///
    /// # Errors
    /// [`XYZParserError::IOError`] if the file cannot be opened or read.
    ///
    /// # Examples
    /// ```
    /// use oxidane::molecule::{Molecule3D,Molecule};
    ///
    /// let molecules = Molecule3D::from_xyz("tests/ethane.xyz").unwrap();
    /// assert_eq!(molecules[0].atomic_numbers.len(), 8);
    /// ```
    pub fn from_xyz<P: AsRef<Path>>(filepath: P) -> Result<Vec<Molecule3D>, XYZParserError> {
        let file = File::open(filepath).map_err(|_| XYZParserError::IOError)?;
        let lines: Vec<String> = io::BufReader::new(file)
            .lines()
            .collect::<Result<_, _>>()
            .map_err(|_| XYZParserError::IOError)?;

        // Frames, each an atom count, a comment and that many atoms: a
        // trajectory or a conformer set is one file of them.
        let mut molecules = Vec::new();
        let mut at = 0;
        while at < lines.len() {
            if lines[at].trim().is_empty() {
                at += 1;
                continue;
            }
            let Ok(count) = lines[at].trim().parse::<usize>() else {
                break;
            };
            let Some(frame) = lines.get(at + 2..at + 2 + count) else {
                return Err(XYZParserError::InvalidAtom(format!(
                    "a frame of {count} atoms with fewer lines after it"
                )));
            };
            let atoms = frame
                .iter()
                .map(|line| Atom::from_xyz_line(line))
                .collect::<Result<Vec<_>, _>>()?;
            molecules.push(Molecule3D::from_atoms(&atoms));
            at += 2 + count;
        }
        if at >= lines.len() {
            return Ok(molecules);
        }

        // Not a count where one should be: read the rest the lenient way,
        // atoms wherever a line reads as one and a blank line between
        // molecules, as files with a damaged first line need.
        let mut atoms = Vec::new();
        let rest = if molecules.is_empty() { 2 } else { at };
        for line in lines.iter().skip(rest) {
            if line.is_empty() && !atoms.is_empty() {
                molecules.push(Molecule3D::from_atoms(&atoms));
                atoms = Vec::new();
                continue;
            }
            let Ok(atom) = Atom::from_xyz_line(line) else {
                continue;
            };
            atoms.push(atom)
        }
        if !atoms.is_empty() {
            molecules.push(Molecule3D::from_atoms(&atoms));
        }
        Ok(molecules)
    }

    pub fn update_atom_charge(&mut self, atom_index: usize, charge: i8) {
        if atom_index < self.charges().len() {
            self.charges_mut()[atom_index] += charge;
        } else {
            debug_assert!(false, "atom index out of bounds, could not update charge");
        }
    }

    /// Bonds every pair of atoms closer than their covalent radii summed and
    /// scaled by `tolerance`, replacing the bonds there were.
    ///
    /// An atom holds at most [`BOND_CAPACITY`] bonds. One with more pairs in
    /// range -- atoms overlapping, or a cloud far denser than any molecule --
    /// keeps those nearest relative to their cutoff, and a bond survives only
    /// if both of its atoms kept it.
    pub fn identify_bonds(&mut self, tolerance: f64) {
        let radii: Vec<Option<f64>> = self
            .atomic_numbers
            .iter()
            .map(|atomic_number| atomic_number.covalent_radius())
            .collect();
        self.atom_bonds = bonds_within(&self.positions, &radii, tolerance);
    }

    /// [`Self::identify_bonds`] with `covalent_radii[atomic_number]` as the
    /// radii; an element past the end of the table bonds to nothing.
    pub fn identify_bonds_alternate_covalent_radii(
        &mut self,
        covalent_radii: &[f64],
        tolerance: f64,
    ) {
        let radii: Vec<Option<f64>> = self
            .atomic_numbers
            .iter()
            .map(|&atomic_number| covalent_radii.get(atomic_number as usize).copied())
            .collect();
        self.atom_bonds = bonds_within(&self.positions, &radii, tolerance);
    }

    pub fn charge(&self) -> i32 {
        if self.atomic_numbers.len() > 1000 {
            self.charges.par_iter().map(|&charge| charge as i32).sum()
        } else {
            self.charges.iter().map(|&charge| charge as i32).sum()
        }
    }

    /// Returns a vector to the center of the Molecule
    ///
    /// # Examples
    /// ```
    /// use oxidane::prelude::*;
    /// let atom1 = Atom::new(6).with_position((0.0, 0.0, 0.0));
    /// let atom2 = Atom::new(6).with_position((1.0, 0.0, 0.0));
    /// let atom3 = Atom::new(6).with_position((2.0, 0.0, 0.0));
    /// let molecule = Molecule3D::from_atoms(&[atom1, atom2, atom3]);
    /// assert_eq!(molecule.center(), Vector3D::new(1.0, 0.0, 0.0));
    /// ```
    pub fn center(&self) -> Vector3D {
        let mut sum = Vector3D::new(0.0, 0.0, 0.0);

        for &position_vector in &self.positions {
            sum += position_vector;
        }

        let count = self.len() as f64;
        sum / count
    }

    pub fn get_atom_position(&self, atom_index: usize) -> Option<Vector3D> {
        self.positions.get(atom_index).copied()
    }

    pub fn number_of_charged_atoms(&self) -> usize {
        self.charges.iter().filter(|&&charge| charge != 0).count()
    }
    pub fn find_angles(&self) -> Vec<BondAngle> {
        let bond_angles: Vec<BondAngle> = self
            .atom_bonds
            .par_iter()
            .enumerate()
            .flat_map(|(atom_index, bonds)| {
                let mut local_bond_angles = Vec::with_capacity(12);
                pairs(bonds).for_each(|slice| {
                    let neighbor1_index = slice[0].target();
                    let neighbor2_index = slice[1].target();
                    let position_vector1 = &self.positions[neighbor1_index];
                    let position_vector2 = &self.positions[atom_index];
                    let position_vector3 = &self.positions[neighbor2_index];

                    let Some(angle) =
                        position_vector1.angle_between_points(position_vector2, position_vector3)
                    else {
                        // No angle when two of the points coincide.
                        return;
                    };

                    local_bond_angles.push(BondAngle::new(
                        angle,
                        (neighbor1_index, atom_index, neighbor2_index),
                    ));
                });
                local_bond_angles
            })
            .collect();
        bond_angles
    }
    /// Identifies all dihedral angles in the molecule and computes their values in radians.
    ///
    /// # Examples
    ///
    /// ```
    /// use oxidane::prelude::*;
    ///
    /// let mut molecule = Molecule3D::from_xyz("tests/ethane.xyz").unwrap().remove(0);
    /// let dihedrals = molecule.dihedrals();
    /// assert_eq!(dihedrals.len(), 9);
    ///
    ///```
    pub fn dihedrals(&mut self) -> Vec<((usize, usize, usize, usize), f64)> {
        let bond_angles = self.find_angles();
        let dihedrals: Vec<((usize, usize, usize, usize), f64)> = bond_angles
            .iter()
            .flat_map(|angle| {
                let (atom1, atom2, atom3) = angle.atoms();

                let Some(bonds) = self.atom_bonds.get(atom1) else {
                    return Vec::new();
                };

                bonds
                    .iter()
                    .filter_map(|&bond| {
                        if bond.target() != atom3 && bond.target() != atom2 && atom3 < bond.target()
                        {
                            let dihedral = (bond.target(), atom1, atom2, atom3);
                            self.dihedral_angle(&dihedral)
                                .map(|dihedral_angle| (dihedral, dihedral_angle))
                        } else {
                            None
                        }
                    })
                    .collect::<Vec<_>>()
            })
            .collect();
        dihedrals
    }
    /// Calculates the signed dihedral angle in radians for four atom indices `(a, b, c, d)`.
    ///
    /// Returns `None` if any atom index is out of bounds or if any three consecutive atoms are collinear.
    ///
    /// # Examples
    ///
    /// ```
    /// use oxidane::molecule::{Molecule3D,Molecule};
    /// let molecule = Molecule3D::from_xyz("tests/ethane.xyz").unwrap().remove(0);
    /// let dihedral_angle = molecule.dihedral_angle(&(0, 1, 2, 3));
    /// assert_eq!(dihedral_angle, Some(0.5807210503904102));
    /// ```
    pub fn dihedral_angle(&self, dihedral: &(usize, usize, usize, usize)) -> Option<f64> {
        if [dihedral.0, dihedral.1, dihedral.2, dihedral.3]
            .iter()
            .any(|&index| index >= self.positions.len())
        {
            return None;
        }
        let (a, b, c, d) = (
            self.positions[dihedral.0],
            self.positions[dihedral.1],
            self.positions[dihedral.2],
            self.positions[dihedral.3],
        );

        let v1 = b - a;
        let v2 = c - b;
        let v3 = d - c;
        let normal1 = v1.cross(&v2);
        let normal2 = v2.cross(&v3);
        let angle = normal1.angle_between(&normal2)?;

        let sign = normal1.cross(&normal2).dot(&v2);
        if sign < 0.0 {
            Some(-angle)
        } else {
            Some(angle)
        }
    }
    /// Calculates the degrees of all atoms.
    ///
    /// # Examples
    /// ```
    /// use oxidane::molecule::{Molecule3D,Molecule};
    /// let molecule = Molecule3D::from_xyz("tests/ethane.xyz").unwrap().remove(0);
    /// let degrees = molecule.degrees();
    /// assert_eq!(degrees, vec![0, 0, 0, 0, 0, 0, 0, 0]);
    /// ```
    pub fn degrees(&self) -> Vec<i8> {
        (0..self.atomic_numbers.len())
            .map(|index| self.degree(index).unwrap_or(0))
            .collect::<Vec<i8>>()
    }

    pub fn degree(&self, atom_index: usize) -> Option<i8> {
        let atomic_number = self.atomic_numbers[atom_index];
        let expected_valency = atomic_number.valencies()?.next()?;
        let actual_valency = self.actual_valency(atom_index);
        // May need to be changed for elements with unknown valencies
        Some(
            actual_valency - expected_valency
                + self.get_charge(atom_index).abs()
                + self.is_atom_radical(atom_index) as i8,
        )
    }
    /// Return the actual valency of the atom based on the number of bonds
    ///
    /// # Examples
    /// ```
    /// use oxidane::prelude::*;
    /// let atom = Atom::new(6);
    /// assert_eq!(atom.actual_valency(), 0);
    /// ```
    pub fn actual_valency(&self, atom_index: usize) -> i8 {
        self.atom_bonds[atom_index]
            .iter()
            .map(|bond| match bond.bond_order() {
                BondOrder::Single => 2,
                BondOrder::Up => 2,
                BondOrder::Down => 2,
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
            .sum::<i8>()
            / 2
    }
    pub fn shift_charge(&mut self, index: usize, neighbor_index: usize, charge: i8) {
        self.update_atom_charge(index, -charge);
        self.update_atom_charge(neighbor_index, charge);
    }

    pub fn identify_bond_types(&mut self) {
        //, previous_state: Option<IntMap<usize,Vec<Bond>>>) {
        let mut degrees = self.degrees();

        //TODO: Implement a way to keep track of previous state

        if degrees.iter().all(|&a| a == 0) {
            return;
        }

        // I am not sure if this is the right place for this.
        // filter for both carbon and a positive degree
        let oversaturated_carbons: Vec<(usize, i8)> = degrees
            .iter()
            .enumerate()
            .flat_map(|(index, degree)| {
                if self.atomic_numbers[index] == 6 && *degree > 0 {
                    Some((index, *degree))
                } else {
                    None
                }
            })
            .collect();

        oversaturated_carbons.iter().for_each(|(index, degree)| {
            let bonds = &self.atom_bonds[*index];
            let mut max_degree = 0;
            let mut max_degree_index = 0;

            for bond in bonds {
                let neighbor_index = bond.target();
                let neighbor_number_of_carbons = self.number_of_bonded_element(neighbor_index, 6);
                if neighbor_number_of_carbons > max_degree {
                    max_degree = neighbor_number_of_carbons;
                    max_degree_index = neighbor_index;
                }
            }

            if max_degree != 0 {
                self.shift_charge(*index, max_degree_index, *degree);
            }
        });

        if !backtrack_bonding(self, &mut degrees) {
            relaxed_backtrack_bonding(self, &mut degrees);
        }
    }

    pub fn split_components(&self) -> Vec<Molecule3D> {
        let mut components = self.get_components();
        if components.len() == 1 {
            return vec![self.clone()];
        }
        // Stereo tags are stored against index-sorted carriers. Preserve their
        // relative order when assigning the fragment's local atom indices.
        for component in &mut components {
            component.sort_unstable();
        }
        let mut new_atom_indices: IntMap<usize, usize> = IntMap::default();
        for component in &components {
            for (new_index, &old_index) in component.iter().enumerate() {
                new_atom_indices.insert(old_index, new_index);
            }
        }

        let mut molecules = Vec::with_capacity(components.len());
        for component in components {
            let atomic_numbers: Vec<u8> = component
                .iter()
                .map(|&index| self.atomic_numbers[index])
                .collect();
            let mut new_bonds = Vec::with_capacity(component.len());
            let new_positions = component
                .iter()
                .map(|&index| self.positions[index])
                .collect();
            let new_charges = component.iter().map(|&index| self.charges[index]).collect();
            let new_is_radical = component
                .iter()
                .map(|&index| self.radical_states[index])
                .collect();

            for &index in component.iter() {
                let mut bonds = self.atom_bonds[index];
                bonds
                    .iter_mut()
                    .for_each(|bond| bond.target = new_atom_indices[&bond.target]);
                new_bonds.push(bonds);
            }

            let molecule = Molecule3D {
                atomic_numbers,
                atom_classes: self
                    .atom_classes
                    .as_ref()
                    .map(|values| component.iter().map(|&index| values[index]).collect()),
                chiral_classes: self
                    .chiral_classes
                    .as_ref()
                    .map(|values| component.iter().map(|&index| values[index]).collect()),
                isotopes: self
                    .isotopes
                    .as_ref()
                    .map(|values| component.iter().map(|&index| values[index]).collect()),
                charges: new_charges,
                radical_states: new_is_radical,
                atom_bonds: new_bonds,
                positions: new_positions,
            };
            molecules.push(molecule);
        }
        molecules
    }

    pub fn rotate_around_center(&mut self, x_angle: f64, y_angle: f64, z_angle: f64) {
        let center = self.center();
        for position in self.positions.iter_mut() {
            *position = position.rotate_around(center, x_angle, y_angle, z_angle);
        }
    }

    /// Finds the shortest path of a set of atoms
    ///
    /// # Examples
    /// ```
    /// use oxidane::molecule::{Molecule3D,Molecule};
    ///
    /// let molecule = Molecule3D::from_xyz("tests/ethane.xyz").unwrap().remove(0);
    /// let mut shortest_path = molecule.find_shortest_path_of_set(&[0, 1, 2]).unwrap();
    /// // The path may come out either way round.
    /// if !(shortest_path[0] < shortest_path[shortest_path.len()-1]) {
    ///     shortest_path.reverse();
    /// }
    /// assert_eq!(shortest_path, vec![1,0,2]);
    /// ```
    ///
    pub fn find_shortest_path_of_set(&self, atoms: &[usize]) -> Option<Vec<usize>> {
        let mut atoms = atoms.to_vec();
        atoms.sort_unstable();
        atoms.dedup();
        let shortest_paths: Vec<Vec<usize>> = pairs(&atoms)
            .par_bridge() // This does not preserve order!
            .flat_map(|combination| self.shortest_path(*combination[0], *combination[1]))
            .collect();

        if shortest_paths.is_empty() {
            return None;
        }

        shortest_paths
            .into_iter()
            .filter(|path| {
                path.len() >= atoms.len() && atoms.iter().all(|atom| path.contains(atom))
            })
            .min_by_key(|path| path.len())
    }

    /// Finds the shortest path between two atoms
    ///
    /// # Arguments
    ///
    /// * `start` - The index of the starting atom
    /// * `end` - The index of the ending atom
    ///
    /// # Examples
    /// ```
    /// use oxidane::molecule::{Molecule3D,Molecule};
    ///
    /// let molecule = Molecule3D::from_xyz("tests/ethane.xyz").unwrap().remove(0);
    /// let shortest_path = molecule.shortest_path(0,1).unwrap();
    /// assert_eq!(shortest_path, vec![0,1]);
    /// ```
    ///
    pub fn shortest_path(&self, start: usize, end: usize) -> Option<Vec<usize>> {
        let mut queue = VecDeque::new();
        let mut visited = vec![false; self.atomic_numbers.len()];
        let mut parent = vec![None; self.atomic_numbers.len()];

        visited[start] = true;
        queue.push_back(start);

        while let Some(current_node) = queue.pop_front() {
            if current_node == end {
                return Some(reconstruct_path(current_node, &parent));
            }
            for &neighbor in &self.atom_bonds[current_node] {
                let target = neighbor.target();
                if !visited[target] {
                    parent[target] = Some(current_node);
                    queue.push_back(target);
                    visited[target] = true;
                }
            }
        }
        None
    }

    // Molecule3D specific implementation
    fn from_atoms_raw(atoms: &[Atom]) -> Self {
        let atomic_numbers = atoms.iter().map(|atom| atom.atomic_number).collect();
        let charges = atoms.iter().map(|atom| atom.charge).collect();
        let radical_states = atoms.iter().map(|atom| atom.radical_state).collect();
        let mut isotopes = None;
        // Zero means "no isotope was written for this atom". Filling in the
        // element's default instead made an unlabelled carbon indistinguishable
        // from one written `[12C]`, which is why `to_smiles` could not emit
        // isotopes at all; it also made an atom's stored isotope depend on
        // whether some *other* atom in the molecule happened to carry one.
        if atoms.iter().any(|atom| atom.isotope().is_some()) {
            isotopes = Some(
                atoms
                    .iter()
                    .map(|atom| atom.isotope().unwrap_or(0))
                    .collect(),
            );
        }
        let atom_bonds = atoms.iter().map(|atom| *atom.bonds()).collect();
        let positions: Vec<Vector3D> = atoms
            .iter()
            .map(|atom| atom.position_vector.unwrap_or_default())
            .collect();

        let mut chirals = None;
        if atoms
            .iter()
            .any(|atom| atom.chiral_class != ChiralClass::None)
        {
            chirals = Some(atoms.iter().map(|atom| atom.chiral_class).collect());
        }
        Molecule3D {
            atomic_numbers,
            charges,
            radical_states,
            atom_bonds,
            positions,
            isotopes,
            chiral_classes: chirals,
            ..Default::default()
        }
    }

    pub fn from_atoms_alternate_covalent_radii(atoms: &[Atom], covalent_radii: &[f64]) -> Self {
        let mut molecule = Molecule3D::from_atoms_raw(atoms);
        molecule.identify_bonds_alternate_covalent_radii(covalent_radii, BOND_TOLERANCE);
        molecule
    }

    pub fn charges(&self) -> &[i8] {
        self.charges.as_slice()
    }

    pub fn names(&self) -> Vec<&str> {
        self.atomic_numbers
            .iter()
            .map(|atom| atom.atomic_symbol().unwrap())
            .collect()
    }

    pub fn morgans_algorithm(&self, max_depth: Option<usize>) -> Vec<usize> {
        let mut vertex_degrees = self
            .atom_bonds
            .iter()
            .map(|bonds| bonds.len())
            .collect::<Vec<_>>();
        let mut buffer = vec![0; self.atomic_numbers.len()];
        let mut last_count = 0;
        let mut depth = 0;
        let max_depth = max_depth.unwrap_or(100);

        loop {
            depth += 1;
            if depth > max_depth {
                eprintln!("Morgan's algorithm did not converge after 100 iterations");
                break;
            }

            for (index, bonds) in self.atom_bonds.iter().enumerate() {
                let sum = bonds.iter().map(|bond| vertex_degrees[bond.target()]).sum();
                buffer[index] = sum;
            }
            for (index, degree) in buffer.iter().enumerate() {
                vertex_degrees[index] = *degree;
            }

            let count = vertex_degrees.iter().copied().collect::<IntSet<usize>>().len();
            if count == last_count {
                break;
            }
            last_count = count;
        }
        vertex_degrees
    }
}
/// Heuristically adjusts bond orders to satisfy valence shells across all atoms.
fn backtrack_bonding(molecule: &mut Molecule3D, degrees: &mut [i8]) -> bool {
    if degrees.iter().all(|&degree| degree >= 0) {
        return true;
    }

    // Find the first unsatisfied atom (negative degree)
    let mut unsatisfied_atom_index = degrees.iter().position(|&degree| degree < 0).unwrap();

    let number_of_double_bonds = molecule.atom_bonds[unsatisfied_atom_index]
        .iter()
        .filter(|&bond| bond.bond_order == BondOrder::Double)
        .count();

    // If there are more than two unsatisfied atoms and an atom already has a double bond then we need to find the next unsatisfied atom
    if number_of_double_bonds > 0 && degrees.iter().filter(|&degree| *degree < 0).count() > 2 {
        for (index, degree) in degrees.iter().enumerate() {
            if *degree < 0 && index > unsatisfied_atom_index {
                unsatisfied_atom_index = index;
                break;
            }
        }
    }

    for &neighbor in &molecule.atom_bonds[unsatisfied_atom_index].clone() {
        let number_of_neighbor_atom_double_bonds = molecule.atom_bonds[neighbor.target]
            .iter()
            .filter(|bond| bond.bond_order == BondOrder::Double)
            .count();

        if Molecule3D::can_increase_bond(unsatisfied_atom_index, neighbor.target, degrees)
            && number_of_neighbor_atom_double_bonds == 0
        {
            increase_bonds(molecule, unsatisfied_atom_index, neighbor.target);
            update_degrees(degrees, unsatisfied_atom_index, neighbor.target, false);
            if backtrack_bonding(molecule, degrees) {
                return true;
            }
            decrease_bonds(molecule, unsatisfied_atom_index, neighbor.target);
            update_degrees(degrees, unsatisfied_atom_index, neighbor.target, true);
        }
    }
    false
}

pub fn increase_bonds(molecule: &mut Molecule3D, atom_index: usize, neighbor_index: usize) {
    for bond in &mut molecule.atom_bonds[atom_index] {
        if bond.target == neighbor_index {
            increase_bond(bond);
        }
    }
    for bond in &mut molecule.atom_bonds[neighbor_index] {
        if bond.target == atom_index {
            increase_bond(bond);
        }
    }
}

pub fn increase_bond(bond: &mut BondTarget) {
    match bond.bond_order {
        BondOrder::Single => bond.bond_order = BondOrder::Double,
        BondOrder::Up => bond.bond_order = BondOrder::Double,
        BondOrder::Down => bond.bond_order = BondOrder::Double,
        BondOrder::Double => bond.bond_order = BondOrder::Triple,
        // TODO handle this in the case of metals
        BondOrder::Triple => bond.bond_order = BondOrder::Quadruple,
        BondOrder::Quadruple => panic!("Cannot increase bond beyond quadruple bond"),
        BondOrder::Aromatic => panic!("Cannot increase bond beyond aromatic bond"),
        // TODO handle this in the case of metals
        BondOrder::Coordinate | BondOrder::CoordinateIn => {
            panic!("Cannot increase bond beyond coordinate bond")
        }
    }
}

pub fn decrease_bonds(molecule: &mut Molecule3D, atom_index: usize, neighbor_index: usize) {
    for bond in &mut molecule.atom_bonds[atom_index] {
        if bond.target == neighbor_index {
            decrease_bond(bond);
        }
    }
    for bond in &mut molecule.atom_bonds[neighbor_index] {
        if bond.target == atom_index {
            decrease_bond(bond);
        }
    }
}

pub fn relaxed_backtrack_bonding(molecule: &mut Molecule3D, degrees: &mut [i8]) -> bool {
    // If all degrees are zero or only one degree is negative (positive charge) then we are done
    if degrees.iter().all(|&degree| degree >= 0) {
        return true;
    }

    // Find the first unsatisfied atom (negative degree)
    let unsatisfied_atom_index = degrees.iter().position(|&degree| degree < 0).unwrap();

    for &neighbor in &molecule.atom_bonds[unsatisfied_atom_index].clone() {
        let number_of_neighbor_atom_double_bonds = molecule.atom_bonds[neighbor.target]
            .iter()
            .filter(|bond| bond.bond_order == BondOrder::Double)
            .count();

        if Molecule3D::can_increase_bond(unsatisfied_atom_index, neighbor.target, degrees)
            && number_of_neighbor_atom_double_bonds == 0
        {
            increase_bonds(molecule, unsatisfied_atom_index, neighbor.target);
            update_degrees(degrees, unsatisfied_atom_index, neighbor.target, false);
            if relaxed_backtrack_bonding(molecule, degrees) {
                return true;
            }
            decrease_bonds(molecule, unsatisfied_atom_index, neighbor.target);
            update_degrees(degrees, unsatisfied_atom_index, neighbor.target, true);
        }
    }

    false
}

impl MoleculeCore for Molecule3D {
    /// `positions` is indexed directly all over this file, so it has to grow
    /// and shrink with the atom count.
    ///
    /// An atom arriving without coordinates — a hydrogen worked out from the
    /// valence model rather than read from the file — is placed on its
    /// neighbour. That is not its geometry, but neither is the origin, and the
    /// origin is worse: it drags the centroid, the bounding box and every
    /// distance to an atom that is not there. Sitting on the parent makes the
    /// bond length zero, which reads as "no geometry for this atom" instead of
    /// inventing one somewhere else entirely.
    fn push_atom_extras(&mut self, atom: &Atom) {
        let position = atom.position_vector.unwrap_or_else(|| {
            atom.bonds
                .first()
                .and_then(|bond| self.positions.get(bond.target()).copied())
                .unwrap_or_default()
        });
        self.positions.push(position);
    }

    fn pop_atom_extras(&mut self) {
        self.positions.pop();
    }

    fn remove_atom_extras(&mut self, atom_index: usize) {
        if atom_index < self.positions.len() {
            self.positions.remove(atom_index);
        }
    }

    fn atom_bonds(&self) -> &Vec<Bonds> {
        &self.atom_bonds
    }
    fn atom_bonds_mut(&mut self) -> &mut Vec<Bonds> {
        &mut self.atom_bonds
    }
    fn atom_classes(&self) -> &Option<Vec<usize>> {
        &self.atom_classes
    }
    fn atom_classes_mut(&mut self) -> &mut Option<Vec<usize>> {
        &mut self.atom_classes
    }
    fn charges(&self) -> &[i8] {
        &self.charges
    }
    fn charges_mut(&mut self) -> &mut Vec<i8> {
        &mut self.charges
    }
    fn atomic_numbers(&self) -> &[u8] {
        &self.atomic_numbers
    }
    fn atomic_numbers_mut(&mut self) -> &mut Vec<u8> {
        &mut self.atomic_numbers
    }

    fn chiral_classes(&self) -> Option<&[ChiralClass]> {
        self.chiral_classes.as_deref()
    }

    fn chiral_classes_mut(&mut self) -> Option<&mut Vec<ChiralClass>> {
        self.chiral_classes.as_mut()
    }

    fn initialize_chiral_classes(&mut self) {
        if !self.chiral_classes.is_some() {
            self.chiral_classes = Some(vec![ChiralClass::None; self.len()]);
        }
    }

    fn isotopes(&self) -> Option<&Vec<u16>> {
        self.isotopes.as_ref()
    }
    fn isotopes_mut(&mut self) -> &mut Option<Vec<u16>> {
        &mut self.isotopes
    }

    fn radical_states(&self) -> &[u8] {
        &self.radical_states
    }

    fn radical_states_mut(&mut self) -> &mut Vec<u8> {
        &mut self.radical_states
    }

    fn is_atom_radical(&self, atom_index: usize) -> bool {
        self.radical_states.get(atom_index).unwrap_or(&0) > &0
    }

    fn set_atom_radical_state(&mut self, atom_index: usize, radical_state: u8) {
        if atom_index < self.radical_states.len() {
            self.radical_states[atom_index] = radical_state;
        } else {
            debug_assert!(
                false,
                "atom index out of bounds, could not set radical state"
            );
        }
    }

    // Molecule3D specific implementation
    fn from_atoms(atoms: &[Atom]) -> Self {
        let mut molecule = Molecule3D::from_atoms_raw(atoms);
        molecule.identify_bonds(BOND_TOLERANCE);
        molecule
    }
}

/// The bonds between atoms at `positions` with covalent radii `radii` (`None`
/// bonds to nothing): every pair closer than `(r1 + r2) * tolerance`, crowded
/// atoms handled as [`Molecule3D::identify_bonds`] describes.
fn bonds_within(positions: &[Vector3D], radii: &[Option<f64>], tolerance: f64) -> Vec<Bonds> {
    let largest = radii.iter().flatten().fold(0.0f64, |a, &b| a.max(b));
    let reach = 2.0 * largest * tolerance;
    let grid = NeighborGrid::new(positions, reach * reach);

    // A candidate is (squared distance over squared cutoff, neighbour); the
    // neighbour breaks ties so the choice does not depend on visiting order.
    type Candidate = (f64, u32);
    let closer = |a: &Candidate, b: &Candidate| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1));
    let kept: Vec<(InlineVec<Candidate, BOND_CAPACITY>, bool)> = (0..positions.len())
        .into_par_iter()
        .map(|index| {
            let mut nearest = InlineVec::<Candidate, BOND_CAPACITY>::new();
            let mut crowded = false;
            let Some(own) = radii[index] else {
                return (nearest, crowded);
            };
            grid.for_each_neighbor(index, |neighbor, distance_squared| {
                let Some(other) = radii[neighbor] else {
                    return;
                };
                let cutoff_squared = ((own + other) * tolerance).powi(2);
                if !(distance_squared < cutoff_squared) {
                    return;
                }
                let candidate = (distance_squared / cutoff_squared, neighbor as u32);
                if nearest.len() < BOND_CAPACITY {
                    nearest.push(candidate);
                    return;
                }
                crowded = true;
                let worst = (0..BOND_CAPACITY)
                    .max_by(|&i, &j| closer(&nearest[i], &nearest[j]))
                    .unwrap();
                if closer(&candidate, &nearest[worst]).is_lt() {
                    nearest[worst] = candidate;
                }
            });
            (nearest, crowded)
        })
        .collect();

    let any_crowded = kept.iter().any(|(_, crowded)| *crowded);
    kept.iter()
        .enumerate()
        .map(|(index, (nearest, _))| {
            let mut bonds: Bonds = nearest
                .iter()
                .filter(|&&(_, neighbor)| {
                    !any_crowded
                        || kept[neighbor as usize]
                            .0
                            .iter()
                            .any(|&(_, back)| back as usize == index)
                })
                .map(|&(_, neighbor)| BondTarget::single(neighbor as usize))
                .collect();
            bonds.sort_by_key(|bond| bond.target());
            bonds
        })
        .collect()
}

/// Every unordered pair of distinct elements, in the order
/// `itertools::combinations(2)` would give them.
fn pairs<T>(items: &[T]) -> impl Iterator<Item = [&T; 2]> + Send
where
    T: Sync,
{
    (0..items.len()).flat_map(move |i| items[i + 1..].iter().map(move |second| [&items[i], second]))
}
