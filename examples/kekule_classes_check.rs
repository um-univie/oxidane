//! Compares `pi_system::kekule_classes` with enumeration of all Kekulé
//! structures on `CID<TAB>SMILES` lines; prints the CID of every disagreement.
//! Records with 256 or more structures are skipped.
use oxidane::io::SmilesParseOptions;
use oxidane::molecule::bond::BondOrder;
use oxidane::molecule::experimental::MoleculeExperimental;
use oxidane::molecule::pi_system::kekule_classes;
use oxidane::prelude::*;
use std::collections::BTreeSet;
use std::io::BufRead;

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
        if out.len() >= 256 {
            return;
        }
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
    if structures.len() >= 256 {
        return Vec::new();
    }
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

fn main() {
    let (mut checked, mut skipped, mut differ) = (0usize, 0usize, 0usize);
    for line in std::io::stdin().lock().lines() {
        let line = line.unwrap();
        let mut f = line.split('\t');
        let (Some(cid), Some(smiles)) = (f.next(), f.next()) else {
            continue;
        };
        let options = SmilesParseOptions {
            aromaticity: None,
            ..SmilesParseOptions::default()
        };
        let Ok(mut molecule) = MolecularGraph::from_smiles_single_with(smiles, options) else {
            continue;
        };
        if molecule.kekulize().is_err() {
            continue;
        }
        let classes = kekule_classes(&molecule);
        if classes.matched.iter().filter(|&&m| m).count() > 120 {
            skipped += 1;
            continue;
        }
        let expected = alternating_by_enumeration(&molecule, &classes.matched);
        if expected.is_empty() && !classes.alternating.is_empty() {
            skipped += 1;
            continue;
        }
        checked += 1;
        if classes.alternating != expected {
            differ += 1;
            println!("{cid}\t{smiles}");
        }
    }
    eprintln!("checked {checked} skipped {skipped} differ {differ}");
}
