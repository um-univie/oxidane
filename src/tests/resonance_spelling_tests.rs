//! Charge-separated and uncharged spellings of one hypervalent compound are
//! different graphs, and canonical SMILES keep them apart; the normalized
//! tautomer and the parent compound give them one form.

use crate::graph_algorithms::mol_canonization::canonicalize_and_sort_smiles;
use crate::molecule::mass_spec::{ParentOptions, parent_smiles};
use crate::molecule::tautomer::{TautomerRules, normalized_smiles};
use crate::prelude::*;

fn canonical(smiles: &str) -> String {
    canonicalize_and_sort_smiles(smiles, true).unwrap()
}

fn normalized(smiles: &str) -> String {
    normalized_smiles(smiles, &TautomerRules::new()).unwrap()
}

fn parent(smiles: &str) -> String {
    parent_smiles(smiles, &ParentOptions::default()).unwrap()
}

fn same(pairs: &[(&str, &str)]) {
    for (separated, folded) in pairs {
        assert_eq!(
            normalized(separated),
            normalized(folded),
            "{separated} vs {folded}"
        );
        assert_eq!(parent(separated), parent(folded), "{separated} vs {folded}");
        let a = MolecularGraph::from_smiles_single(separated).unwrap();
        let b = MolecularGraph::from_smiles_single(folded).unwrap();
        assert_eq!(
            a.molecular_formula().to_string(),
            b.molecular_formula().to_string()
        );
        assert_eq!(a.formal_charge(), b.formal_charge());
    }
}

#[test]
fn oxoanions_and_oxides_read_with_the_fewest_charges() {
    same(&[
        ("[O-][Cl+3]([O-])([O-])[O-]", "[O-]Cl(=O)(=O)=O"),
        ("[O-][Cl+3]([O-])([O-])O", "OCl(=O)(=O)=O"),
        ("[O-][Cl+](O)(O)O", "OCl(=O)(O)O"),
        ("[O-][Cl+2]([O-])[O-]", "[O-]Cl(=O)=O"),
        ("[O][Cl+2]([O-])[O-]", "[O]Cl(=O)=O"),
        ("[O-][I+2]([O-])[O-]", "[O-]I(=O)=O"),
        ("[O-][Br+2]([O-])[O-].[K+]", "[O-]Br(=O)=O.[K+]"),
        ("C[S+](C)[O-]", "CS(C)=O"),
        ("C[P+](C)(C)[O-]", "CP(C)(C)=O"),
        ("O=[AsH+][O-]", "O=[AsH]=O"),
        ("CC[S+2]([O-])([O-])CC", "CCS(=O)(=O)CC"),
    ]);
}

#[test]
fn ylides_read_with_the_double_bond() {
    same(&[
        ("C[P+](C)(C)[CH2-]", "CP(C)(C)=C"),
        ("C[S+](C)[CH2-]", "CS(C)=C"),
    ]);
}

#[test]
fn the_positive_charge_goes_to_phosphorus_not_nitrogen() {
    same(&[(
        "CC(C)(C)NP(C)(=[NH+]C(C)(C)C)c1ccccc1",
        "CC(C)(C)N[P+](C)(NC(C)(C)C)c1ccccc1",
    )]);
}

#[test]
fn second_period_centres_stay_charge_separated() {
    // Nitrogen has no valence of five: these have no uncharged form.
    for smiles in ["C[N+](=O)[O-]", "[O-][n+]1ccccc1", "C[N+](C)(C)[O-]"] {
        let molecule = MolecularGraph::from_smiles_single(smiles).unwrap();
        let charged = (0..molecule.len())
            .filter(|&atom| molecule.get_atom_charge(atom) != 0)
            .count();
        assert_eq!(charged, 2, "{smiles}");
    }
}

#[test]
fn a_sulfoxide_keeps_its_configuration() {
    let separated = normalized("C[S@+]([O-])c1ccccc1");
    let folded = normalized("C[S@](=O)c1ccccc1");
    assert_eq!(separated, folded);
    assert_ne!(folded, normalized("C[S@@](=O)c1ccccc1"));
    assert_ne!(
        canonical("C[S@+]([O-])c1ccccc1"),
        canonical("C[S@](=O)c1ccccc1")
    );
}

#[test]
fn a_sulfoxide_with_its_charges_reversed_folds_too() {
    same(&[("C[S-](C)#[O+]", "CS(C)=O")]);
}

/// A phosphonic acid drawn with a protonated P=O beside a phosphonate oxygen
/// is the neutral acid: the cation moves to phosphorus and folds with the
/// anion. ChemRecon stores such records from RDKit both ways.
#[test]
fn a_protonated_phosphonate_is_the_acid() {
    same(&[
        ("CP(=[OH+])(O)[O-]", "CP(=O)(O)O"),
        ("Cc1ccc(S(=[OH+])(=O)[O-])cc1", "Cc1ccc(S(=O)(=O)O)cc1"),
    ]);
}
