pub mod aromaticity;
pub mod base;
pub mod bond;
pub mod canonical;
pub mod charges;
pub mod chirality;
pub mod cip;
pub mod crippen;
pub mod descriptors;
pub mod draw;
pub mod embed;
pub mod experimental;
pub mod featurize;
pub mod fingerprint;
pub mod forcefield;
pub mod graph;
pub mod lewis;
pub mod mass_spec;
pub mod matching;
pub mod methods;
pub mod minimize;
pub mod molecular_geometry;
pub mod molecular_graph;
pub mod molecular_system;
pub mod neighbor_grid;
pub mod pi_system;
pub mod reaction;
pub mod ring_aromaticity;
pub mod rule;
pub mod rule_algebra;
pub mod scaffold;
pub mod shape;
pub mod stereo_edit;
pub mod stereocentres;
mod substructure;
pub mod tautomer;
pub mod tautomer_key_reader;
pub mod topology;
pub mod traits;
pub mod utils;

pub use base::Molecule;
pub use bond::{BondAngle, BondChange, BondState};
pub use canonical::CanonicalMolecule;
pub use molecular_geometry::MolecularGeometry;
pub use molecular_graph::{MolecularGraph, SplitError};
pub use molecular_system::MolecularSystem;
pub use neighbor_grid::NeighborGrid;

/// Former name of [`MolecularGeometry`], kept so existing code still builds.
#[deprecated(since = "0.7.0", note = "renamed to `MolecularGeometry`")]
pub type Molecule3D = MolecularGeometry;

/// Former path of [`molecular_geometry`], kept so existing code still builds.
#[deprecated(since = "0.7.0", note = "renamed to `molecular_geometry`")]
pub mod molecule3d {
    #[allow(deprecated)]
    pub use super::Molecule3D;
    pub use super::molecular_geometry::*;
}

pub use crate::{
    atom::Atom,
    molecule::bond::{BondOrder, BondTarget},
    molecule::chirality::{ChiralClass, ChiralClassifier},
    vector::Vector3D,
};
