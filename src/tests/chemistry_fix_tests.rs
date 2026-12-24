//! Readers, charges, geometry and isotopes that gave wrong answers without
//! failing.

use crate::graph_algorithms::mol_canonization::canonicalize_and_sort_smiles;
use crate::io::parse_sdf_file;
use crate::molecular_formula::MolecularFormula;
use crate::molecule::MolecularGeometry;
use crate::molecule::charges::gasteiger_charges;
use crate::molecule::descriptors::MolecularDescriptors;
use crate::molecule::graph::AtomLabelImplicitHydrogens;
use crate::molecule::shape::plane_of_best_fit;
use crate::prelude::*;
use crate::vector::Vector3D;
use std::io::Cursor;

fn canonical(smiles: &str) -> String {
    canonicalize_and_sort_smiles(smiles, false).unwrap()
}

/// A V2000 benzene, bonds of `bond_type`, followed by `tail`.
fn benzene_sdf(bond_type: u8, tail: &str) -> String {
    let mut out = String::from("benzene\n  test\n\n  6  6  0  0  0  0  0  0  0  0999 V2000\n");
    for index in 0..6 {
        let angle = index as f64 * std::f64::consts::PI / 3.0;
        out.push_str(&format!(
            "{:>10.4}{:>10.4}{:>10.4} C   0  0  0  0  0  0  0  0  0  0  0  0\n",
            1.4 * angle.cos(),
            1.4 * angle.sin(),
            0.0
        ));
    }
    for index in 0..6 {
        out.push_str(&format!(
            "{:>3}{:>3}{:>3}  0\n",
            index + 1,
            (index + 1) % 6 + 1,
            bond_type
        ));
    }
    out.push_str("M  END\n$$$$\n");
    out.push_str(tail);
    out
}

fn sdf_smiles(sdf: &str) -> Result<Vec<String>, crate::io::SDFParseError> {
    let entries = parse_sdf_file(Cursor::new(sdf.to_string()))?;
    Ok(MolecularGeometry::from_sdf_entries(entries)?
        .iter()
        .map(|molecule| molecule.to_smiles())
        .collect())
}

#[test]
fn a_v2000_bond_of_type_four_is_aromatic() {
    let smiles = sdf_smiles(&benzene_sdf(4, "")).unwrap();
    assert_eq!(canonical(&smiles[0]), canonical("c1ccccc1"));
}

#[test]
fn blank_lines_after_the_last_record_end_the_file() {
    assert_eq!(sdf_smiles(&benzene_sdf(4, "\n\n")).unwrap().len(), 1);
    assert_eq!(sdf_smiles(&benzene_sdf(4, "\n")).unwrap().len(), 1);
}

#[test]
fn a_bond_written_twice_is_an_error() {
    let sdf = benzene_sdf(4, "").replacen("  2  3  4  0", "  1  2  4  0", 1);
    assert!(sdf_smiles(&sdf).is_err());
}

#[test]
fn every_frame_of_an_xyz_is_its_own_molecule() {
    let frame = "3\nwater\nO 0.0 0.0 0.0\nH 0.96 0.0 0.0 0.1\nH -0.24 0.93 0.0\n";
    let path = std::env::temp_dir().join(format!("oxidane-frames-{}.xyz", std::process::id()));
    std::fs::write(&path, format!("{frame}{frame}")).unwrap();
    let molecules = MolecularGeometry::from_xyz(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    assert_eq!(molecules.len(), 2);
    assert!(molecules.iter().all(|molecule| molecule.len() == 3));
    assert_eq!(molecules[0].atom_bonds()[0].len(), 2);
}

#[test]
fn smiles_ring_labels_and_aromatic_bonds_read_as_rdkit_reads_them() {
    for smiles in ["C%00CC%00", "C%05CC%05", "C%01CC1"] {
        assert!(MolecularGraph::from_smiles(smiles).is_err(), "{smiles}");
    }
    assert_eq!(canonical("C%10CC%10"), canonical("C1CC1"));
    assert_eq!(canonical("C1:C:C:C:C:C1"), canonical("c1ccccc1"));
}

#[test]
fn spelled_out_chirality_is_held_to_the_shape_at_reads_back_as() {
    for smiles in ["C[C@TH1]", "F[C@AL1]/C=C/F", "C[C@H](N)C[C@AL1](=O)O"] {
        assert!(MolecularGraph::from_smiles(smiles).is_err(), "{smiles}");
    }
    assert_eq!(canonical("C[C@TH2](N)(O)F"), canonical("C[C@@](N)(O)F"));
    assert_eq!(
        canonical("OC(Cl)=[C@AL1]=C(C)F"),
        canonical("OC(Cl)=[C@]=C(C)F")
    );
}

#[test]
fn an_angle_between_points_is_the_angle_at_the_middle() {
    let degrees = 104.5f64;
    let oxygen = Vector3D::new(0.0, 0.0, 0.0);
    let first = Vector3D::new(1.0, 0.0, 0.0);
    let second = Vector3D::new(degrees.to_radians().cos(), degrees.to_radians().sin(), 0.0);
    let angle = first.angle_between_points(&oxygen, &second).unwrap();
    assert!((angle.to_degrees() - degrees).abs() < 1e-9);
}

#[test]
fn a_symmetric_top_is_not_flat() {
    let s = 1.09 / 3f64.sqrt();
    let methane = [
        Vector3D::new(0.0, 0.0, 0.0),
        Vector3D::new(s, s, s),
        Vector3D::new(s, -s, -s),
        Vector3D::new(-s, s, -s),
        Vector3D::new(-s, -s, s),
    ];
    assert!(plane_of_best_fit(&methane) > 0.3);
    let flat = [
        Vector3D::new(0.0, 0.0, 0.0),
        Vector3D::new(1.0, 0.0, 0.0),
        Vector3D::new(0.0, 1.0, 0.0),
    ];
    assert!(plane_of_best_fit(&flat) < 1e-9);
}

#[test]
fn gasteiger_charges_match_rdkit() {
    // RDKit's ComputeGasteigerCharges, heavy atoms.
    for (smiles, expected) in [
        ("C", vec![-0.078]),
        ("c1ccccc1", vec![-0.062; 6]),
        ("CC(=O)[O-]", vec![-0.0, 0.0, -0.0, -0.0]),
        ("[NH4+]", vec![-0.369]),
    ] {
        let mut molecule = MolecularGraph::from_smiles_single(smiles).unwrap();
        molecule.add_hydrogens();
        let charges = gasteiger_charges(&molecule);
        if smiles == "CC(=O)[O-]" {
            // The two oxygens share the charge, whichever was drawn with it.
            assert!((charges[2] - charges[3]).abs() < 1e-9, "{charges:?}");
            assert!((charges[2] + 0.550).abs() < 0.005, "{charges:?}");
            continue;
        }
        for (atom, want) in expected.iter().enumerate() {
            assert!(
                (charges[atom] - want).abs() < 0.005,
                "{smiles}: {charges:?}"
            );
        }
    }
}

#[test]
fn radiolabels_have_masses() {
    let tritiated = MolecularGraph::from_smiles_single("[3H]OC").unwrap();
    assert!(tritiated.molecular_weight().is_finite());
    let fluorine = MolecularGraph::from_smiles_single("[18F]C").unwrap();
    assert!((fluorine.molecular_weight() - 33.03).abs() < 0.05);
}

#[test]
fn an_isotope_pattern_starts_at_the_lightest_isotopes() {
    let selenium: MolecularFormula = "Se".parse().unwrap();
    let pattern = selenium.isotopic_pattern(6, 1);
    assert!(pattern[0].0 < 80.0, "{pattern:?}");
    let total: f64 = pattern.iter().map(|&(_, abundance)| abundance).sum();
    assert!((total - 1.0).abs() < 1e-9);
}

#[test]
fn atom_labels_order_the_same_by_sort_and_by_comparison() {
    use crate::molecule::chirality::ChiralType;
    let carbon = AtomLabelImplicitHydrogens::new(6, 0, false, ChiralType::None, 0);
    let nitrogen = AtomLabelImplicitHydrogens::new(7, 0, false, ChiralType::None, 0);
    assert_eq!(carbon.partial_cmp(&nitrogen), Some(carbon.cmp(&nitrogen)));
    assert!(carbon < nitrogen);
}

#[test]
fn silicon_rings_key_the_same_however_they_are_written() {
    // Silicon was outside the aromaticity model, so `[si]` input was
    // kekulized with whatever structure the reader found first, and the
    // benzo ring came out quinoid: a different key from the Kekule input.
    let key = canonical("C[si]1ccc2ccccc2c1");
    assert_eq!(key, canonical("C[Si]1=CC2=CC=CC=C2C=C1"));
    assert_eq!(key, canonical("C[Si]1=Cc2ccccc2C=C1"));
    assert_eq!(canonical("C[Si]1=CC=CC=C1"), canonical("C[si]1ccccc1"));
    // A silole's tetrahedral silicon is no aromatic atom.
    assert!(!canonical("C[Si]1(C)C=CC=C1").contains("[si"));
}

#[test]
fn elements_the_model_never_makes_aromatic_cannot_be_written_aromatic() {
    for smiles in ["C[ge]1ccc2ccccc2c1", "C[sn]1ccccc1", "C[hg]1ccccc1"] {
        assert!(MolecularGraph::from_smiles(smiles).is_err(), "{smiles}");
    }
    assert!(MolecularGraph::from_smiles("C[Ge]1=CC2=CC=CC=C2C=C1").is_ok());
}

#[test]
fn aromatic_silicon_tautomer_key_ignores_atom_order() {
    // The tautomer model left silicon out of conjugation, so once silicon
    // rings were aromatic, the Kekule partner localization happened to give
    // a ring silicon was frozen into the key, and it changed with atom order.
    use crate::graph_algorithms::mol_canonization::reorder_molecule;
    use crate::molecule::tautomer::{TautomerRules, tautomer_key};
    let rules = TautomerRules::new();
    for smiles in ["C1=NC=[Si][Si]=C1", "CC[Si]1=[SiH]N=CC=C1"] {
        let molecule = MolecularGraph::from_smiles_single(smiles).unwrap();
        let key = tautomer_key(&molecule, &rules);
        let count = molecule.len();
        for shift in 1..count {
            let labeling: Vec<usize> = (0..count)
                .map(|i| (2 * count - 1 - i + shift) % count)
                .collect();
            let mut permuted = molecule.clone();
            reorder_molecule(&mut permuted, &labeling);
            assert_eq!(
                tautomer_key(&permuted, &rules),
                key,
                "{smiles} shift {shift}"
            );
        }
    }
}
