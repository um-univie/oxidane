// Each test file wraps its tests in a module of its own name; removing the
// wrapper would re-indent every file for no change in behaviour.
#![allow(clippy::module_inception)]
mod canonization_stress_tests;
mod charges_tests;
mod chiral_canonization_tests;
mod chirality_tests;
mod cip_tests;
mod embed_tests;
mod fingerprint_tests;
mod inchi_tests;
mod matching_tests;
mod mces_tests;
mod ml_tests;
#[cfg(feature = "ml")]
mod aimnet2_tests;
#[cfg(feature = "ml")]
mod nn_tests;
mod mcsplit_tests;
mod mass_spec_tests;
mod methods_tests;
mod publication_regression_tests;
mod reaction_tests;
mod rxn_tests;
mod sdf_tests;
mod smarts_tests;
mod ring_aromaticity_tests;
mod smiles_tests;
mod atom_class_tests;
mod dative_bond_tests;
mod resonance_spelling_tests;
mod meaningless_stereo_tests;
mod split_tests;
mod tautomer_tests;
mod lewis_tests;

mod bond_capacity_tests;
mod hostile_input_tests;
mod chemistry_fix_tests;
mod forcefield_tests;
mod mmff_tests;
