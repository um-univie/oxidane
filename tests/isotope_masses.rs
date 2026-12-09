// The prelude brings MoleculeCore and MolecularDescriptors into scope
// together; `monoisotopic_mass` must resolve without naming either.
use oxidane::molecular_formula::MolecularFormula;
use oxidane::prelude::*;

#[test]
fn explicit_isotopes_contribute_their_own_masses() {
    for (smiles, expected) in [
        ("[13CH4]", 13.00335483507 + 4.0 * 1.00782503223),
        ("[2H]O[2H]", 2.0 * 2.01410177812 + 15.99491461957),
        ("[18OH2]", 17.99915961286 + 2.0 * 1.00782503223),
    ] {
        let molecule = MolecularGraph::from_smiles_single(smiles).unwrap();
        assert!(
            (molecule.monoisotopic_mass() - expected).abs() < 1e-8,
            "{smiles}"
        );
    }
    let ordinary = MolecularGraph::from_smiles_single("C").unwrap();
    let labelled = MolecularGraph::from_smiles_single("[13CH4]").unwrap();
    assert!(
        (labelled.molecular_weight() - ordinary.molecular_weight() - (13.00335483507 - 12.0106))
            .abs()
            < 1e-8
    );
    let mut atom = Atom::new(6);
    atom.isotope = Some(13);
    assert!((atom.monoisotopic_mass().unwrap() - 13.00335483507).abs() < 1e-8);
}

#[test]
fn unspecified_and_wildcard_isotopes_keep_their_meaning() {
    let molecule = MolecularGraph::from_smiles_single("C").unwrap();
    assert!((molecule.monoisotopic_mass() - 16.03130012892).abs() < 1e-8);
    let labelled_dummy = MolecularGraph::from_smiles_single("[13*]").unwrap();
    assert_eq!(labelled_dummy.molecular_weight(), 0.0);
    assert_eq!(labelled_dummy.monoisotopic_mass(), 0.0);
}

#[test]
fn unavailable_isotope_masses_do_not_silently_fall_back() {
    let mut molecule = MolecularGraph::from_smiles_single("C").unwrap();
    *molecule.isotopes_mut() = Some(vec![999]);
    assert!(molecule.molecular_weight().is_nan());
    assert!(molecule.monoisotopic_mass().is_nan());
    let mut atom = Atom::new(6);
    atom.isotope = Some(999);
    assert_eq!(atom.monoisotopic_mass(), None);
    atom.isotope = Some(0);
    assert_eq!(atom.monoisotopic_mass(), Some(12.0));
}

#[test]
fn elements_without_a_standard_atomic_weight_use_their_longest_lived_nuclide() {
    // Americium and heavier have no standard atomic weight. They used to
    // count as 0 Da, so [Cm] weighed nothing and curium salts looked light.
    for (smiles, expected) in [
        ("[Am]", 243.0613813),
        ("[Cm]", 247.0703541),
        ("[No]", 259.10103),
        ("[Rf]", 267.12179),
        ("[Og]", 294.21392),
    ] {
        let molecule = MolecularGraph::from_smiles_single(smiles).unwrap();
        assert!(
            (molecule.molecular_weight() - expected).abs() < 1e-6,
            "{smiles}: {}",
            molecule.molecular_weight()
        );
        let formula = MolecularFormula::from_molecule(&molecule);
        assert!(
            (formula.molecular_mass() - expected).abs() < 1e-6,
            "{smiles}"
        );
    }
    let chloride = MolecularGraph::from_smiles_single("Cl[Cm](Cl)Cl").unwrap();
    assert!((chloride.molecular_weight() - (247.0703541 + 3.0 * 35.4515)).abs() < 1e-6);
    // Elements with a standard atomic weight keep it.
    let uranium = MolecularGraph::from_smiles_single("[U]").unwrap();
    assert!((uranium.molecular_weight() - 238.02891).abs() < 1e-4);
}
