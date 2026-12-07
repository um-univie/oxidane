//! Atom classes, the numbers reaction databases use for atom-to-atom maps.

use crate::graph_algorithms::mol_canonization::{canonize_mol, canonize_mol_with_atom_classes};
use crate::prelude::*;

fn mapped(smiles: &str) -> String {
    MolecularGraph::from_smiles_single(smiles)
        .unwrap()
        .to_smiles_with_atom_classes()
}

#[test]
fn classes_are_written_back() {
    assert_eq!(mapped("[CH3:1][CH2:2][OH:3]"), "[CH3:1][CH2:2][OH:3]");
    assert_eq!(mapped("[NH4+:7]"), "[NH4+:7]");
    assert_eq!(mapped("[13CH3:12]O"), "[13CH3:12]O");
    assert_eq!(mapped("[cH:1]1ccccc1"), "[cH:1]1ccccc1");
    assert_eq!(mapped("C[C@H:4](N)O"), "C[C@H:4](N)O");
}

#[test]
fn class_zero_is_no_class() {
    assert_eq!(mapped("[CH3:0]O"), "CO");
}

#[test]
fn plain_writer_ignores_classes() {
    let molecule = MolecularGraph::from_smiles_single("[CH3:1][OH:2]").unwrap();
    assert_eq!(molecule.to_smiles(), "CO");
}

#[test]
fn written_classes_read_back_unchanged() {
    for smiles in [
        "[CH3:3][C:1](=[O:2])[OH:4]",
        "[nH:5]1cc[cH:2]c1",
        "[Na+:1].[Cl-:2]",
    ] {
        let once = mapped(smiles);
        assert_eq!(mapped(&once), once, "{smiles}");
    }
}

#[test]
fn canonization_carries_classes_with_their_atoms() {
    let left = MolecularGraph::from_smiles_single("[OH:3][CH2:2][CH3:1]").unwrap();
    let right = MolecularGraph::from_smiles_single("[CH3:1][CH2:2][OH:3]").unwrap();
    let left = canonize_mol(&left);
    let right = canonize_mol(&right);
    assert_eq!(
        left.to_smiles_with_atom_classes(),
        right.to_smiles_with_atom_classes()
    );
    assert_eq!(left.to_smiles(), right.to_smiles());
}

#[test]
fn symmetric_atoms_with_different_classes_write_one_way() {
    let pairs = [
        ("[CH3:1]C([CH3:2])O", "[CH3:2]C([CH3:1])O"),
        ("O[CH2:5]C[CH2:6]O", "O[CH2:6]C[CH2:5]O"),
        ("[cH:1]1[cH:2]cccc1", "[cH:2]1[cH:1]cccc1"),
        (
            "OC(=O)[CH2:9]C([CH2:8]C(=O)O)(O)C(=O)O",
            "OC(=O)[CH2:8]C([CH2:9]C(=O)O)(O)C(=O)O",
        ),
    ];
    for (left, right) in pairs {
        let left =
            canonize_mol_with_atom_classes(&MolecularGraph::from_smiles_single(left).unwrap());
        let right =
            canonize_mol_with_atom_classes(&MolecularGraph::from_smiles_single(right).unwrap());
        assert_eq!(
            left.to_smiles_with_atom_classes(),
            right.to_smiles_with_atom_classes()
        );
    }
}

#[test]
fn counting_classes_leaves_the_plain_canonical_form() {
    for smiles in [
        "[CH3:1]C([CH3:2])O",
        "[cH:2]1[cH:1]cccc1",
        "C[C@H:3](N)C(=O)O",
        "[CH3:4]C(=O)[O-].[Na+:1]",
        "c1ccccc1",
    ] {
        let molecule = MolecularGraph::from_smiles_single(smiles).unwrap();
        assert_eq!(
            canonize_mol_with_atom_classes(&molecule).to_smiles(),
            canonize_mol(&molecule).to_smiles(),
            "{smiles}"
        );
    }
}

#[test]
fn mapped_canonical_form_is_a_fixed_point() {
    for smiles in [
        "[CH3:1]C([CH3:2])O",
        "[cH:2]1[cH:1]cccc1",
        "O[CH2:5]C[CH2:6]O",
    ] {
        let once =
            canonize_mol_with_atom_classes(&MolecularGraph::from_smiles_single(smiles).unwrap())
                .to_smiles_with_atom_classes();
        let twice =
            canonize_mol_with_atom_classes(&MolecularGraph::from_smiles_single(&once).unwrap())
                .to_smiles_with_atom_classes();
        assert_eq!(once, twice);
    }
}

#[test]
fn every_writing_of_a_mapped_benzene_agrees() {
    // All six rotations and both directions of one mapped ring.
    let ring = ["[cH:1]", "[cH:2]", "c", "[cH:4]", "c", "c"];
    let mut written = std::collections::BTreeSet::new();
    for start in 0..6 {
        for step in [1, 5] {
            let atoms: Vec<&str> = (0..6).map(|i| ring[(start + i * step) % 6]).collect();
            let smiles = format!(
                "{}1{}{}{}{}{}1",
                atoms[0], atoms[1], atoms[2], atoms[3], atoms[4], atoms[5]
            );
            let molecule = MolecularGraph::from_smiles_single(&smiles).unwrap();
            written.insert(canonize_mol_with_atom_classes(&molecule).to_smiles_with_atom_classes());
        }
    }
    assert_eq!(written.len(), 1, "{written:?}");
}

#[test]
fn among_interchangeable_atoms_the_lower_class_comes_first() {
    for smiles in ["[CH3:2]C([CH3:1])O", "[CH3:1]C([CH3:2])O"] {
        let molecule = MolecularGraph::from_smiles_single(smiles).unwrap();
        assert_eq!(
            canonize_mol_with_atom_classes(&molecule).to_smiles_with_atom_classes(),
            "OC([CH3:1])[CH3:2]"
        );
    }
}
