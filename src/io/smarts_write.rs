//! Molecular topology queries whose parsed atom order is the graph's order.
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;

use crate::graph_algorithms::mol_canonization::update_chirality_for_reorder;
use crate::io::SmilesInternals;
use crate::molecule::chirality::{
    ChiralClass, index_sorted_allene_carriers, index_sorted_neighbors,
};
use crate::molecule::{MolecularGraph, base::MoleculeCore, bond::BondOrder};

/// A molecular graph cannot be represented by this SMARTS writer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SmartsWriteError {
    /// There is no atom to query.
    Empty,
    /// A stereo annotation has no complete representable carrier frame.
    Stereochemistry,
    /// The SMARTS reader does not support this bond order.
    BondOrder(BondOrder),
}

impl std::fmt::Display for SmartsWriteError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Empty => write!(f, "cannot export an empty graph as SMARTS"),
            Self::Stereochemistry => write!(
                f,
                "stereo annotation has no complete representable frame; use drop_stereo=true for a topology query"
            ),
            Self::BondOrder(order) => write!(f, "unsupported SMARTS bond order: {order:?}"),
        }
    }
}

impl std::error::Error for SmartsWriteError {}

impl MolecularGraph {
    /// Writes a SMARTS with query atom `i` corresponding to graph atom
    /// `i`. All atoms, including explicit hydrogens, are written. Extract the
    /// desired atoms first to make a heavy-atom or rooted fragment query.
    ///
    /// Queries constrain element, formal charge, stated isotope and bond order.
    /// Unlabelled isotopes, radical states, hydrogen counts, degree, ring
    /// membership and atom aromaticity are not constrained. Aromatic *bonds*
    /// are retained, including in cut rings. Atomic number zero is a wildcard,
    /// still subject to its charge and any bonds.
    ///
    /// Each atom is a separate dot term, with bonds written as ring closures
    /// across dots. The dots do not require separate target components. Labels
    /// are reused, using extended `%(n)` labels beyond 99 simultaneous open
    /// bonds. The text is deterministic for a fixed graph order, not canonical.
    ///
    /// Atom and double-bond stereo are preserved unless `drop_stereo = true`.
    /// The graph itself is never changed. Coordinate bonds constrain bond order;
    /// the native graph does not distinguish donor and acceptor endpoints.
    pub fn to_smarts(&self, drop_stereo: bool) -> Result<String, SmartsWriteError> {
        if self.number_of_atoms() == 0 {
            return Err(SmartsWriteError::Empty);
        }
        let directional = self
            .atom_bonds()
            .iter()
            .flatten()
            .any(|bond| matches!(bond.bond_order(), BondOrder::Up | BondOrder::Down));
        let directions = if drop_stereo {
            BTreeMap::new()
        } else {
            self.stereo_bond_directions()
        };
        let emission = if !drop_stereo
            && self.chiral_classes().is_some_and(|classes| {
                classes.iter().any(|c| {
                    matches!(
                        c,
                        ChiralClass::SP(_) | ChiralClass::TB(_) | ChiralClass::OH(_)
                    )
                })
            }) {
            self.smiles_emission_orders()
        } else {
            Vec::new()
        };
        let mut topology;
        let graph = if directional {
            topology = self.clone();
            topology.remove_stereochemistry();
            &topology
        } else {
            self
        };
        let mut free: BTreeSet<usize> = BTreeSet::new();
        let mut next_label = 1;
        let mut open = BTreeMap::new();
        let mut result = String::new();
        for (atom, &number) in graph.atomic_numbers().iter().enumerate() {
            if atom != 0 {
                result.push('.');
            }
            result.push('[');
            if let Some(isotope) = graph.get_isotope(atom) {
                write!(result, "{isotope}").unwrap();
            }
            if number == 0 {
                result.push('*');
            } else {
                write!(result, "#{number}").unwrap();
            }
            if !drop_stereo {
                let class = self.get_chiral_class(atom);
                let degree = self.atom_bonds()[atom].len();
                let complete = match class {
                    ChiralClass::TH(_) => (3..=4).contains(&degree),
                    ChiralClass::AL(_) => index_sorted_allene_carriers(self, atom).is_some(),
                    ChiralClass::SP(_) => degree == 4,
                    ChiralClass::TB(_) => degree == 5,
                    ChiralClass::OH(_) => degree == 6,
                    _ => true,
                };
                if !complete {
                    return Err(SmartsWriteError::Stereochemistry);
                }
                let class = match class {
                    ChiralClass::SP(_) | ChiralClass::TB(_) | ChiralClass::OH(_) => {
                        update_chirality_for_reorder(
                            class,
                            &emission[atom],
                            &index_sorted_neighbors(self, atom),
                        )
                    }
                    other => other,
                };
                // All bonds are closures in sorted-neighbour order. This is
                // also the stored reference order for TH and AL carriers.
                match class {
                    ChiralClass::TH(n @ 1..=2) => {
                        write!(result, "@TH{n}").unwrap();
                    }
                    ChiralClass::AL(n @ 1..=2) => {
                        write!(result, "@AL{n}").unwrap();
                    }
                    ChiralClass::SP(n @ 1..=3) => {
                        write!(result, "@SP{n}").unwrap();
                    }
                    ChiralClass::TB(n @ 1..=20) => {
                        write!(result, "@TB{n}").unwrap();
                    }
                    ChiralClass::OH(n @ 1..=30) => {
                        write!(result, "@OH{n}").unwrap();
                    }
                    ChiralClass::None => {}
                    ChiralClass::CisTransClockwise | ChiralClass::CisTransCounterclockwise => {
                        if !self.atom_bonds()[atom].iter().any(|b| {
                            directions.contains_key(&(atom.min(b.target()), atom.max(b.target())))
                        }) {
                            return Err(SmartsWriteError::Stereochemistry);
                        }
                    }
                    _ => return Err(SmartsWriteError::Stereochemistry),
                }
            }
            write!(result, ";{:+}]", graph.charges()[atom]).unwrap();
            let mut bonds: Vec<_> = graph.atom_bonds()[atom].iter().collect();
            bonds.sort_unstable_by_key(|bond| bond.target());
            // Reuse closed labels only after this atom, never twice on one atom.
            let mut closed = Vec::new();
            for bond in bonds {
                let other = bond.target();
                let mut symbol = match bond.bond_order() {
                    BondOrder::Single => "-",
                    BondOrder::Double => "=",
                    BondOrder::Triple => "#",
                    BondOrder::Aromatic => ":",
                    BondOrder::Quadruple => "$",
                    BondOrder::Coordinate => {
                        if atom < other {
                            "->"
                        } else {
                            "<-"
                        }
                    }
                    order => return Err(SmartsWriteError::BondOrder(order)),
                };
                if let Some(&up) = directions.get(&(atom.min(other), atom.max(other))) {
                    let up = up ^ (atom > other);
                    symbol = match (bond.bond_order(), up) {
                        (BondOrder::Single, true) => "/",
                        (BondOrder::Single, false) => "\\",
                        (BondOrder::Aromatic, true) => ":&/",
                        (BondOrder::Aromatic, false) => ":&\\",
                        _ => return Err(SmartsWriteError::Stereochemistry),
                    };
                }
                let label = if other < atom {
                    let label = open.remove(&(other, atom)).expect("previously opened bond");
                    closed.push(label);
                    label
                } else {
                    let label = free.pop_first().unwrap_or_else(|| {
                        let label = next_label;
                        next_label += 1;
                        label
                    });
                    open.insert((atom, other), label);
                    label
                };
                if label < 10 {
                    write!(result, "{symbol}{label}").unwrap();
                } else if label < 100 {
                    write!(result, "{symbol}%{label}").unwrap();
                } else {
                    write!(result, "{symbol}%({label})").unwrap();
                }
            }
            free.extend(closed);
        }
        Ok(result)
    }
}
