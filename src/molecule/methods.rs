//! Method forms of the crate's free functions on molecules.
//!
//! Fingerprints, charges, rings, identity keys, scaffolds, force fields and
//! shape descriptors live in their own modules as free functions, which stay
//! the reference. The traits here make them reachable from a molecule, so
//! `mol.morgan_fingerprint(2)` reads like `mol.to_smiles()`, and the prelude
//! brings them into scope.
//!
//! ```
//! use oxidane::prelude::*;
//!
//! let aspirin = MolecularGraph::from_smiles_single("CC(=O)Oc1ccccc1C(=O)O").unwrap();
//! let fingerprint = aspirin.morgan_fingerprint(2);
//! assert!(!fingerprint.environments.is_empty());
//! assert_eq!(aspirin.murcko_scaffold().to_canonical_smiles(), "c1ccccc1");
//! let conformer = aspirin.embed_3d().unwrap();
//! assert!(conformer.energy().unwrap().is_finite());
//! ```

use crate::io::ToSMILES;
use crate::molecule::MolecularGeometry;
use crate::molecule::MolecularGraph;
use crate::molecule::base::{Molecule, MoleculeCore};
use crate::molecule::fingerprint::{
    BitFingerprint, CircularFingerprint, Fingerprint, MinHash, atom_pair_fingerprint,
    circular_fingerprint, maccs_keys, map4_fingerprint, mhfp_fingerprint,
    topological_torsion_fingerprint,
};
use crate::molecule::forcefield::{Field, UntypedAtom};
use crate::molecule::mass_spec::{ParentOptions, parent_components};
use crate::molecule::scaffold::{framework_key, murcko_framework, murcko_scaffold, scaffold_key};
use crate::molecule::shape::{ShapeDescriptors, shape_descriptors, usr, usrcat};
use crate::molecule::tautomer::{TautomerRules, normalize, tautomer_key};
use crate::molecule::topology::{DistanceMatrix, smallest_rings, topological_distances};

/// Fingerprints, as methods. See [`crate::molecule::fingerprint`].
pub trait MoleculeFingerprints: MoleculeCore {
    /// The Morgan (ECFP-style) fingerprint of `radius` bonds:
    /// [`circular_fingerprint`].
    fn morgan_fingerprint(&self, radius: usize) -> CircularFingerprint {
        circular_fingerprint(self, radius)
    }

    /// Atom pairs up to `max_distance` bonds apart: [`atom_pair_fingerprint`].
    fn atom_pair_fingerprint(&self, max_distance: usize) -> Fingerprint {
        atom_pair_fingerprint(self, max_distance)
    }

    /// Topological torsions: [`topological_torsion_fingerprint`].
    fn topological_torsion_fingerprint(&self) -> Fingerprint {
        topological_torsion_fingerprint(self)
    }

    /// MHFP with `permutations` hash functions: [`mhfp_fingerprint`].
    fn mhfp_fingerprint(&self, radius: usize, permutations: usize) -> MinHash {
        mhfp_fingerprint(self, radius, permutations)
    }

    /// MAP4 with `permutations` hash functions: [`map4_fingerprint`].
    fn map4_fingerprint(&self, radius: usize, max_distance: usize, permutations: usize) -> MinHash {
        map4_fingerprint(self, radius, max_distance, permutations)
    }
}

impl<M: MoleculeCore + ?Sized> MoleculeFingerprints for M {}

/// Rings, distances and ion mass, as methods.
pub trait MoleculeTopology: MoleculeCore {
    /// The smallest set of smallest rings, as atom indices:
    /// [`smallest_rings`].
    fn smallest_rings(&self) -> Vec<Vec<usize>> {
        smallest_rings(self)
    }

    /// Shortest-path bond counts between all atom pairs:
    /// [`topological_distances`].
    fn topological_distances(&self) -> DistanceMatrix {
        topological_distances(self)
    }

    /// The monoisotopic mass less the electrons the formal charge removes:
    /// [`crate::molecule::mass_spec::ion_mass`].
    fn ion_mass(&self) -> f64
    where
        Self: Sized,
    {
        crate::molecule::mass_spec::ion_mass(self)
    }
}

impl<M: MoleculeCore + ?Sized> MoleculeTopology for M {}

/// Canonical forms and tautomers, as methods.
pub trait MoleculeIdentity: Molecule + Clone + ToSMILES {
    /// The canonical SMILES:
    /// [`crate::graph_algorithms::mol_canonization::canonize_mol`], written.
    fn to_canonical_smiles(&self) -> String {
        crate::graph_algorithms::mol_canonization::canonize_mol(self).to_smiles()
    }

    /// The tautomer key under `rules`: [`tautomer_key`].
    fn tautomer_key(&self, rules: &TautomerRules) -> String {
        tautomer_key(self, rules)
    }

    /// The normalized tautomer under `rules`, `None` if there is none:
    /// [`normalize`].
    fn normalized_tautomer(&self, rules: &TautomerRules) -> Option<Self> {
        normalize(self, rules)
    }
}

impl<M: Molecule + Clone + ToSMILES> MoleculeIdentity for M {}

impl MolecularGraph {
    /// The 166 MACCS keys: [`maccs_keys`].
    pub fn maccs_keys(&self) -> BitFingerprint {
        maccs_keys(self)
    }

    /// The Bemis-Murcko scaffold: rings and the linkers between them, with
    /// exocyclic double bonds kept. [`murcko_scaffold`].
    pub fn murcko_scaffold(&self) -> MolecularGraph {
        murcko_scaffold(self)
    }

    /// The generic framework: the scaffold with every atom carbon and every
    /// bond single. [`murcko_framework`].
    pub fn murcko_framework(&self) -> MolecularGraph {
        murcko_framework(self)
    }

    /// The canonical SMILES of the scaffold, empty without rings:
    /// [`scaffold_key`].
    pub fn scaffold_key(&self) -> String {
        scaffold_key(self)
    }

    /// The canonical SMILES of the generic framework: [`framework_key`].
    pub fn framework_key(&self) -> String {
        framework_key(self)
    }

    /// The parent compound of this record, one molecule per component kept:
    /// [`parent_components`].
    pub fn parent(&self, options: &ParentOptions) -> Vec<MolecularGraph> {
        parent_components(vec![self.clone()], options)
    }
}

impl MolecularGeometry {
    /// MMFF94 for this molecule, or UFF where MMFF94 cannot type an atom,
    /// with every pair of atoms interacting, also across fragments, as
    /// MMFF94 defines the energy of a system: [`Field::best_for_with`]. An
    /// ion pair or a solute with its waters gets the energy the MMFF94
    /// validation suite gives it; the embedder's relaxation, which places
    /// fragments independently, uses [`Field::best_for`] without these terms.
    pub fn force_field(&self) -> Result<Field, UntypedAtom> {
        Field::best_for_with(self, true)
    }

    /// The force-field energy in kcal/mol at the current coordinates, under
    /// [`MolecularGeometry::force_field`].
    pub fn energy(&self) -> Result<f64, UntypedAtom> {
        Ok(self.force_field()?.energy(&self.positions))
    }

    /// Minimizes the coordinates in place under [`MolecularGeometry::force_field`]
    /// for at most `max_iterations` L-BFGS steps and returns the final energy
    /// in kcal/mol.
    pub fn minimize(&mut self, max_iterations: usize) -> Result<f64, UntypedAtom> {
        let field = self.force_field()?;
        Ok(field.minimize(&mut self.positions, max_iterations))
    }

    /// Ultrafast shape recognition descriptors of the coordinates: [`usr`].
    pub fn usr(&self) -> Vec<f64> {
        usr(&self.positions)
    }

    /// USRCAT, USR with pharmacophore-typed atom subsets: [`usrcat`].
    pub fn usrcat(&self) -> Vec<f64> {
        usrcat(&self.to_graph(), &self.positions)
    }

    /// Principal moments and the shape descriptors derived from them:
    /// [`shape_descriptors`].
    pub fn shape_descriptors(&self) -> ShapeDescriptors {
        shape_descriptors(self, &self.positions)
    }
}
