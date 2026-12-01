//! Carry local stereo through graph edits using explicit atom correspondence.
use crate::graph_algorithms::mol_canonization::{
    compute_cistrans_sides, update_chirality_for_reorder,
};
use crate::io::SmilesInternals;
use crate::molecule::chirality::{
    ChiralClass, index_sorted_allene_carriers, index_sorted_neighbors, tetrahedral_tag_for_order,
};
use crate::molecule::{MolecularGraph, base::MoleculeCore, bond::BondOrder};

/// Invalid product-to-source atom correspondence.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StereoMappingError {
    /// Expected one entry per atom of the edited graph.
    Length,
    /// A source atom index is out of range.
    Index(usize),
    /// A source atom is used by two product atoms.
    Duplicate(usize),
}

impl std::fmt::Display for StereoMappingError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "invalid stereo atom mapping: {self:?}")
    }
}
impl std::error::Error for StereoMappingError {}

impl MolecularGraph {
    /// Restores the source's stereo on surviving local frames after an edit.
    /// `origins[new]` is the source atom, or `None` for a newly added atom.
    /// Existing product stereo is replaced; mapping errors leave it untouched.
    ///
    /// Tetrahedral and coordination centres retain geometry when their atom
    /// identity, neighbour identities and bond orders survive; allene and
    /// alkene stereo also require the terminal frames to survive. Reordering
    /// atoms remaps parity, rather than copying `@`/`@@` or locking CIP labels.
    /// Frames whose connectivity changed lose their annotations. No geometry
    /// is invented for new centres or replacements of deleted ligands.
    pub fn restore_stereochemistry_from(
        &mut self,
        source: &Self,
        origins: &[Option<usize>],
    ) -> Result<(), StereoMappingError> {
        if origins.len() != self.number_of_atoms() {
            return Err(StereoMappingError::Length);
        }
        let mut destination = vec![None; source.number_of_atoms()];
        for (new, &old) in origins.iter().enumerate() {
            if let Some(old) = old {
                let slot = destination
                    .get_mut(old)
                    .ok_or(StereoMappingError::Index(old))?;
                if slot.replace(new).is_some() {
                    return Err(StereoMappingError::Duplicate(old));
                }
            }
        }
        if !source.has_stereochemistry() {
            self.remove_stereochemistry();
            return Ok(());
        }
        let (sides, double_bonds) = compute_cistrans_sides(source);
        let old_emission = source.smiles_emission_orders();
        // Strip directional markers consistently before comparing bond orders.
        let mut reference = source.clone();
        reference.remove_stereochemistry();
        self.remove_stereochemistry();
        let new_emission = self.smiles_emission_orders();
        let mapped = |atoms: &[usize]| -> Option<Vec<usize>> {
            atoms.iter().map(|&atom| destination[atom]).collect()
        };
        let same_frame = |old: usize| -> bool {
            let Some(new) = destination[old] else {
                return false;
            };
            if reference.atomic_numbers()[old] != self.atomic_numbers()[new]
                || reference.charges()[old] != self.charges()[new]
                || reference.get_isotope(old) != self.get_isotope(new)
                || reference.radical_states()[old] != self.radical_states()[new]
            {
                return false;
            }
            let before: Option<Vec<_>> = reference.atom_bonds()[old]
                .iter()
                .map(|bond| destination[bond.target()].map(|target| (target, bond.bond_order())))
                .collect();
            let Some(mut before) = before else {
                return false;
            };
            let mut after: Vec<_> = self.atom_bonds()[new]
                .iter()
                .map(|bond| (bond.target(), bond.bond_order()))
                .collect();
            before.sort_unstable();
            after.sort_unstable();
            before == after
        };
        let mut classes = vec![ChiralClass::None; self.number_of_atoms()];
        for (old, &class) in source.chiral_classes().unwrap_or(&[]).iter().enumerate() {
            let Some(new) = destination[old] else {
                continue;
            };
            if !same_frame(old) {
                continue;
            }
            classes[new] = match class {
                ChiralClass::TH(tag) => {
                    let before = mapped(&index_sorted_neighbors(source, old)).unwrap();
                    ChiralClass::TH(tetrahedral_tag_for_order(
                        tag,
                        &before,
                        &index_sorted_neighbors(self, new),
                    ))
                }
                ChiralClass::AL(tag) => {
                    if !source.atom_bonds()[old]
                        .iter()
                        .all(|bond| same_frame(bond.target()))
                    {
                        continue;
                    }
                    match (
                        index_sorted_allene_carriers(source, old),
                        index_sorted_allene_carriers(self, new),
                    ) {
                        (Some(before), Some(after)) => match mapped(&before) {
                            Some(before) => {
                                ChiralClass::AL(tetrahedral_tag_for_order(tag, &before, &after))
                            }
                            None => ChiralClass::None,
                        },
                        _ => ChiralClass::None,
                    }
                }
                ChiralClass::CisTransClockwise | ChiralClass::CisTransCounterclockwise => continue,
                other => match mapped(&old_emission[old]) {
                    Some(before) => {
                        update_chirality_for_reorder(other, &before, &new_emission[new])
                    }
                    None => ChiralClass::None,
                },
            };
        }
        for (old_a, old_b) in double_bonds {
            if !same_frame(old_a) || !same_frame(old_b) {
                continue;
            }
            let (a, b) = (destination[old_a].unwrap(), destination[old_b].unwrap());
            let first_side = |new: usize, old: usize| {
                self.atom_bonds()[new]
                    .iter()
                    .find(|bond| bond.bond_order() != BondOrder::Double)
                    .and_then(|bond| origins[bond.target()])
                    .and_then(|old_neighbor| sides.get(&(old, old_neighbor)))
                    .copied()
            };
            if let (Some(side_a), Some(side_b)) = (first_side(a, old_a), first_side(b, old_b)) {
                classes[a] = ChiralClass::CisTransCounterclockwise;
                classes[b] = if side_a == side_b {
                    ChiralClass::CisTransCounterclockwise
                } else {
                    ChiralClass::CisTransClockwise
                };
            }
        }
        self.chiral_classes = classes
            .iter()
            .any(|class| *class != ChiralClass::None)
            .then_some(classes);
        Ok(())
    }
}
