//! `pi_system::kekule_classes` against brute-force enumeration of all Kekulé
//! structures.
use oxidane::io::SmilesParseOptions;
use oxidane::molecule::bond::BondOrder;
use oxidane::molecule::experimental::MoleculeExperimental;
use oxidane::molecule::pi_system::kekule_classes;
use oxidane::prelude::*;
use std::collections::BTreeSet;

/// Alternating bonds by enumeration: double in some but not every perfect
/// matching of the matched atoms over the bonds between them.
fn alternating_by_enumeration(molecule: &MolecularGraph, matched: &[bool]) -> Vec<(usize, usize)> {
    let n = molecule.len();
    let mut edges = Vec::new();
    for a in 0..n {
        for bond in &molecule.atom_bonds()[a] {
            let b = bond.target();
            if a < b
                && matched[a]
                && matched[b]
                && matches!(bond.bond_order(), BondOrder::Single | BondOrder::Double)
            {
                edges.push((a, b));
            }
        }
    }
    let atoms: Vec<usize> = (0..n).filter(|&a| matched[a]).collect();
    let mut structures: Vec<BTreeSet<(usize, usize)>> = Vec::new();
    fn walk(
        atoms: &[usize],
        edges: &[(usize, usize)],
        partner: &mut Vec<Option<usize>>,
        out: &mut Vec<BTreeSet<(usize, usize)>>,
    ) {
        let Some(&first) = atoms.iter().find(|&&a| partner[a].is_none()) else {
            out.push(
                edges
                    .iter()
                    .copied()
                    .filter(|&(a, b)| partner[a] == Some(b))
                    .collect(),
            );
            return;
        };
        for &(a, b) in edges {
            let other = if a == first {
                b
            } else if b == first {
                a
            } else {
                continue;
            };
            if partner[other].is_none() {
                partner[first] = Some(other);
                partner[other] = Some(first);
                walk(atoms, edges, partner, out);
                partner[first] = None;
                partner[other] = None;
            }
        }
    }
    walk(&atoms, &edges, &mut vec![None; n], &mut structures);
    let mut alternating: Vec<(usize, usize)> = edges
        .iter()
        .copied()
        .filter(|edge| {
            let present = structures.iter().filter(|s| s.contains(edge)).count();
            present > 0 && present < structures.len()
        })
        .collect();
    alternating.sort_unstable();
    alternating
}

#[test]
fn classification_agrees_with_enumeration() {
    for smiles in [
        "c1ccccc1",
        "c1ccc2ccccc2c1",
        "c1ccc2cc3ccccc3cc2c1",
        "c1ccc2c(c1)ccc1ccccc12",
        "C1=CC2=CC=CC2=C1",
        "c1cc2ccc1C=Cc1ccc(cc1)C=C2",
        "C1=CC=C2C(=C1)C3=CC=CC=C23",
        "CC1=CC=CC=CC=C1C",
        "C=C1C=CC=C1",
        "O=c1cccc[nH]1",
        "c1cc2cc3ccc(cc4ccc(cc5ccc(cc1n2)[nH]5)n4)[nH]3",
        "C1=CC=C2C=C3C=CC=CC3=CC2=C1",
        "c1cc2ccc3cccc4ccc(c1)c2c34",
        "C/C=C/c1ccccc1",
        "c1ccc2[nH]ccc2c1",
    ] {
        let options = SmilesParseOptions {
            aromaticity: None,
            ..SmilesParseOptions::default()
        };
        let mut molecule = MolecularGraph::from_smiles_single_with(smiles, options).unwrap();
        molecule.kekulize().unwrap();
        let classes = kekule_classes(&molecule);
        let expected = alternating_by_enumeration(&molecule, &classes.matched);
        assert_eq!(classes.alternating, expected, "{smiles}");
    }
}

#[test]
fn bond_shift_isomers_and_benzene_rings() {
    let options = SmilesParseOptions {
        aromaticity: None,
        ..SmilesParseOptions::default()
    };
    // Every bond of benzene alternates; the C=C of styrene's vinyl group does not.
    let mut styrene = MolecularGraph::from_smiles_single_with("C=CC1=CC=CC=C1", options).unwrap();
    styrene.kekulize().unwrap();
    let classes = kekule_classes(&styrene);
    assert_eq!(classes.alternating.len(), 6);
    assert!(!classes.is_alternating(0, 1));
    // A stated geometry fixes its double bond.
    let mut stilbene =
        MolecularGraph::from_smiles_single_with("C(/c1ccccc1)=C/c1ccccc1", options).unwrap();
    stilbene.kekulize().unwrap();
    assert_eq!(kekule_classes(&stilbene).alternating.len(), 12);
}
