//! Recorded reactions: reaction SMILES and MDL RXN files.
//!
//! A reaction database stores each reaction as its participants, reactants on
//! one side and products on the other, with an atom map that pairs each
//! reactant atom with the product atom it becomes. The map is written as atom
//! classes, `[CH3:1]`, in reaction SMILES and in the atom-atom mapping column
//! of each MOL block of an RXN file, and it is read here into each molecule's
//! atom classes.
//!
//! These are records, not transformations: nothing here applies a reaction to
//! a molecule. For that see [`crate::molecule::reaction::ReactionSmarts`].
//!
//! ```
//! use oxidane::io::ReactionRecord;
//! use oxidane::prelude::*;
//!
//! let reaction =
//!     ReactionRecord::from_reaction_smiles("[CH3:1][OH:2].[Na+:3]>>[CH3:1][O-:2].[Na+:3]").unwrap();
//! assert_eq!(reaction.reactants.len(), 2);
//! assert_eq!(reaction.products.len(), 2);
//! assert_eq!(reaction.to_reaction_smiles(true), "[CH3:1][OH:2].[Na+:3]>>[CH3:1][O-:2].[Na+:3]");
//! assert_eq!(reaction.atom_map().len(), 3);
//! ```

use std::fmt;

use crate::graph_algorithms::mol_canonization::{canonize_mol, canonize_mol_with_atom_classes};
use crate::io::{MOLParseError, SDFParseError, SMILESParseError, parse_sdf_file};
use crate::molecule::{MolecularGeometry, MolecularGraph};
use crate::prelude::*;

/// Why a reaction could not be read.
#[derive(Debug)]
pub enum ReactionRecordError {
    /// A reaction SMILES needs two `>`, as in `A>>B` or `A>C>B`.
    NotAReaction(String),
    /// One participant's SMILES does not parse.
    Smiles(SMILESParseError),
    /// The RXN header, `$RXN` and the counts line, is missing or malformed.
    Header(String),
    /// One participant's MOL block does not parse.
    MolBlock(MOLParseError),
    /// The counts line promised a different number of MOL blocks.
    Count { expected: usize, found: usize },
}

impl fmt::Display for ReactionRecordError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotAReaction(text) => {
                write!(
                    f,
                    "a reaction SMILES needs the form A>>B or A>C>B, got {text:?}"
                )
            }
            Self::Smiles(error) => write!(f, "{error}"),
            Self::Header(reason) => write!(f, "RXN header: {reason}"),
            Self::MolBlock(error) => write!(f, "MOL block: {error}"),
            Self::Count { expected, found } => {
                write!(
                    f,
                    "the counts line names {expected} MOL blocks, the file holds {found}"
                )
            }
        }
    }
}

impl std::error::Error for ReactionRecordError {}

impl From<SMILESParseError> for ReactionRecordError {
    fn from(error: SMILESParseError) -> Self {
        Self::Smiles(error)
    }
}

/// A recorded reaction: its reactants, agents and products, each a molecule
/// whose atom classes hold the atom map.
#[derive(Debug, Clone, Default)]
pub struct ReactionRecord {
    pub reactants: Vec<MolecularGraph>,
    /// What a reaction SMILES writes between the two `>`: solvents, catalysts
    /// and reagents that are no part of the atom balance.
    pub agents: Vec<MolecularGraph>,
    pub products: Vec<MolecularGraph>,
}

/// One atom of a reaction, as the participant it belongs to and its index in
/// that participant.
pub type ParticipantAtom = (usize, usize);

impl ReactionRecord {
    /// Reads a reaction SMILES, `reactants>agents>products`. Each component of
    /// a side is one participant. Anything after the first whitespace, such as
    /// a CXSMILES extension or a name, is ignored.
    pub fn from_reaction_smiles(smiles: &str) -> Result<Self, ReactionRecordError> {
        let text = smiles.split_whitespace().next().unwrap_or("");
        // A `>` right after a `-` is the head of a dative bond, `N->[Mg]`,
        // and separates nothing.
        let mut sides: Vec<&str> = Vec::new();
        let mut start = 0;
        for (index, byte) in text.bytes().enumerate() {
            if byte == b'>' && !(index > 0 && text.as_bytes()[index - 1] == b'-') {
                sides.push(&text[start..index]);
                start = index + 1;
            }
        }
        sides.push(&text[start..]);
        if sides.len() != 3 {
            return Err(ReactionRecordError::NotAReaction(smiles.to_string()));
        }
        let side = |part: &str| -> Result<Vec<MolecularGraph>, ReactionRecordError> {
            if part.is_empty() {
                return Ok(Vec::new());
            }
            Ok(MolecularGraph::from_smiles(part)?)
        };
        Ok(Self {
            reactants: side(sides[0])?,
            agents: side(sides[1])?,
            products: side(sides[2])?,
        })
    }

    /// Reads an MDL RXN file (V2000): `$RXN`, three header lines, the counts
    /// line, then one `$MOL` block for each reactant, then each product, then
    /// each agent where the counts line names agents. Hydrogens the blocks
    /// leave implicit are added and the atom-atom mapping column becomes the
    /// atom classes, as in [`MolecularGeometry::from_sdf`].
    pub fn from_rxn(rxn: &str) -> Result<Self, ReactionRecordError> {
        let lines: Vec<&str> = rxn.lines().collect();
        let start = lines
            .iter()
            .position(|line| !line.trim().is_empty())
            .ok_or_else(|| ReactionRecordError::Header("the file is empty".into()))?;
        let first = lines[start].trim_end();
        if !first.starts_with("$RXN") {
            return Err(ReactionRecordError::Header(format!(
                "expected $RXN, found {first:?}"
            )));
        }
        if first.contains("V3000") {
            return Err(ReactionRecordError::Header(
                "V3000 RXN files are not supported".into(),
            ));
        }
        let counts = lines
            .get(start + 4)
            .ok_or_else(|| ReactionRecordError::Header("no counts line".into()))?;
        let count = |from: usize| -> Result<usize, ReactionRecordError> {
            let field = counts
                .get(from..(from + 3).min(counts.len()))
                .unwrap_or("")
                .trim();
            if field.is_empty() {
                return Ok(0);
            }
            field
                .parse()
                .map_err(|_| ReactionRecordError::Header(format!("bad counts line {counts:?}")))
        };
        let (reactants, products, agents) = (count(0)?, count(3)?, count(6)?);

        let mut blocks: Vec<String> = Vec::new();
        let mut current: Option<String> = None;
        for line in &lines[start + 5..] {
            if line.starts_with("$MOL") {
                if let Some(block) = current.take() {
                    blocks.push(block);
                }
                current = Some(String::new());
            } else if let Some(block) = current.as_mut() {
                block.push_str(line);
                block.push('\n');
            }
        }
        if let Some(block) = current.take() {
            blocks.push(block);
        }
        let expected = reactants + products + agents;
        if blocks.len() != expected {
            return Err(ReactionRecordError::Count {
                expected,
                found: blocks.len(),
            });
        }
        let mut molecules = blocks
            .iter()
            .map(|block| read_mol_block(block))
            .collect::<Result<Vec<_>, _>>()?
            .into_iter();
        let mut take = |n: usize| molecules.by_ref().take(n).collect::<Vec<_>>();
        let reactants = take(reactants);
        let products = take(products);
        let agents = take(agents);
        Ok(Self {
            reactants,
            agents,
            products,
        })
    }

    /// The reaction SMILES of the participants in the order held, with the
    /// atom map when `atom_classes` is set.
    pub fn to_reaction_smiles(&self, atom_classes: bool) -> String {
        let write = |molecules: &[MolecularGraph]| {
            molecules
                .iter()
                .map(|molecule| {
                    if atom_classes {
                        molecule.to_smiles_with_atom_classes()
                    } else {
                        molecule.to_smiles()
                    }
                })
                .collect::<Vec<_>>()
                .join(".")
        };
        format!(
            "{}>{}>{}",
            write(&self.reactants),
            write(&self.agents),
            write(&self.products)
        )
    }

    /// The canonical reaction SMILES: each participant canonical, the
    /// participants of each side sorted. With `atom_classes` the map is
    /// written and counted, as [`canonize_mol_with_atom_classes`] counts it,
    /// so every writing of one mapped reaction gives one string. The map
    /// numbers themselves are kept as written; two mappings that differ only
    /// in their numbering give different strings.
    pub fn to_canonical_reaction_smiles(&self, atom_classes: bool) -> String {
        let write = |molecules: &[MolecularGraph]| {
            let mut written: Vec<String> = molecules
                .iter()
                // Read back through SMILES first: a molecule from an RXN
                // file keeps its hydrogens as atoms, and canonisation is
                // defined on the hydrogen-suppressed graph a SMILES gives.
                .map(|molecule| {
                    let written = if atom_classes {
                        molecule.to_smiles_with_atom_classes()
                    } else {
                        molecule.to_smiles()
                    };
                    MolecularGraph::from_smiles(&written)
                        .unwrap_or_else(|_| vec![molecule.clone()])
                        .iter()
                        .map(|part| {
                            if atom_classes {
                                canonize_mol_with_atom_classes(part).to_smiles_with_atom_classes()
                            } else {
                                canonize_mol(part).to_smiles()
                            }
                        })
                        .collect::<Vec<_>>()
                        .join(".")
                })
                .collect();
            written.sort();
            written.join(".")
        };
        format!(
            "{}>{}>{}",
            write(&self.reactants),
            write(&self.agents),
            write(&self.products)
        )
    }

    /// The atom map as pairs of a reactant atom and the product atom with the
    /// same class, in order of the class. Each atom is given as its
    /// participant's index and its index there. A class found on one side
    /// only, or twice on one side, gives no pair.
    pub fn atom_map(&self) -> Vec<(ParticipantAtom, ParticipantAtom)> {
        let sides = [&self.reactants, &self.products];
        let [left, right] = sides.map(|molecules| {
            let mut by_class: std::collections::BTreeMap<usize, Vec<ParticipantAtom>> =
                std::collections::BTreeMap::new();
            for (participant, molecule) in molecules.iter().enumerate() {
                let Some(classes) = molecule.atom_classes() else {
                    continue;
                };
                for (atom, &class) in classes.iter().enumerate() {
                    if class > 0 {
                        by_class.entry(class).or_default().push((participant, atom));
                    }
                }
            }
            by_class
        });
        left.iter()
            .filter_map(|(class, atoms)| {
                let partners = right.get(class)?;
                (atoms.len() == 1 && partners.len() == 1).then(|| (atoms[0], partners[0]))
            })
            .collect()
    }
}

fn read_mol_block(block: &str) -> Result<MolecularGraph, ReactionRecordError> {
    let to_error = |error: SDFParseError| match error {
        SDFParseError::MOLParseError(error) => ReactionRecordError::MolBlock(error),
        SDFParseError::IoError(error) => {
            ReactionRecordError::MolBlock(MOLParseError::IoError(error))
        }
    };
    let entries = parse_sdf_file(std::io::Cursor::new(block.as_bytes())).map_err(to_error)?;
    let mut molecules = MolecularGeometry::from_sdf_entries(entries).map_err(to_error)?;
    if molecules.len() != 1 {
        return Err(ReactionRecordError::Count {
            expected: 1,
            found: molecules.len(),
        });
    }
    Ok(molecules.remove(0).to_graph())
}
