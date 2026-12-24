//! Writing invariance under Kekulé placement, checked exhaustively.
//!
//! Reads one SMILES per line from stdin. For each molecule, every Kekulé
//! structure of its conjugated systems is enumerated (up to `MAX_STRUCTURES`),
//! each is written as a Kekulé SMILES in the input atom order and canonicalized
//! again. Perception that depends only on the molecule gives one canonical SMILES
//! for all of them. Prints, tab-separated, the input, the number of Kekulé
//! structures and the number of distinct canonical SMILES, followed by those
//! strings when there is more than one.
//!
//! The structures enumerated are the perfect matchings of the atoms that need
//! exactly one π bond (`pi_system::pi_demand`) and get it from a single or
//! double bond to another such atom: the same set that
//! `pi_system::canonical_kekule_structure` normalizes.
use oxidane::graph_algorithms::mol_canonization::canonicalize_and_sort_smiles;
use oxidane::io::SmilesParseOptions;
use oxidane::molecule::bond::BondOrder;
use oxidane::molecule::experimental::MoleculeExperimental;
use oxidane::molecule::pi_system::pi_demands;
use oxidane::prelude::*;
use std::collections::BTreeSet;
use std::io::{self, BufRead, Write};

/// Enumeration stops here; a molecule with more Kekulé structures is reported
/// with the count reached.
const MAX_STRUCTURES: usize = 256;

fn set_order(molecule: &mut MolecularGraph, a: usize, b: usize, order: BondOrder) {
    for (from, to) in [(a, b), (b, a)] {
        for bond in molecule.atom_bonds_mut()[from].iter_mut() {
            if bond.target() == to {
                bond.bond_order = order;
            }
        }
    }
}

fn enumerate(
    atoms: &[usize],
    adjacency: &[Vec<usize>],
    partner: &mut Vec<Option<usize>>,
    out: &mut Vec<Vec<Option<usize>>>,
) {
    if out.len() >= MAX_STRUCTURES {
        return;
    }
    let Some(&first) = atoms.iter().find(|&&atom| partner[atom].is_none()) else {
        out.push(partner.clone());
        return;
    };
    for &other in &adjacency[first] {
        if partner[other].is_none() {
            partner[first] = Some(other);
            partner[other] = Some(first);
            enumerate(atoms, adjacency, partner, out);
            partner[first] = None;
            partner[other] = None;
        }
    }
}

fn check(smiles: &str) -> Result<(usize, BTreeSet<String>), String> {
    let options = SmilesParseOptions {
        aromaticity: None,
        ..SmilesParseOptions::default()
    };
    let mut molecule =
        MolecularGraph::from_smiles_single_with(smiles, options).map_err(|e| format!("{e:?}"))?;
    molecule.kekulize()?;
    let n = molecule.len();
    let demand = pi_demands(&molecule);
    let mut double_inside = vec![0u8; n];
    let mut committed_outside = vec![0u8; n];
    let mut considered = Vec::new();
    for atom in 0..n {
        for bond in &molecule.atom_bonds()[atom] {
            let target = bond.target();
            let order = bond.bond_order();
            if demand[atom] == 1
                && demand[target] == 1
                && matches!(order, BondOrder::Single | BondOrder::Double)
            {
                if order == BondOrder::Double {
                    double_inside[atom] += 1;
                }
                if atom < target {
                    considered.push((atom, target));
                }
            } else {
                committed_outside[atom] += match order {
                    BondOrder::Double => 1,
                    BondOrder::Triple => 2,
                    _ => 0,
                };
            }
        }
    }
    let matched: Vec<bool> = (0..n)
        .map(|a| demand[a] == 1 && double_inside[a] == 1 && committed_outside[a] == 0)
        .collect();
    let edges: Vec<(usize, usize)> = considered
        .into_iter()
        .filter(|&(a, b)| matched[a] && matched[b])
        .collect();
    let mut adjacency = vec![Vec::new(); n];
    for &(a, b) in &edges {
        adjacency[a].push(b);
        adjacency[b].push(a);
    }
    let atoms: Vec<usize> = (0..n).filter(|&a| matched[a]).collect();
    let mut structures = Vec::new();
    enumerate(&atoms, &adjacency, &mut vec![None; n], &mut structures);
    let mut canonical = BTreeSet::new();
    for structure in &structures {
        let mut copy = molecule.clone();
        for &(a, b) in &edges {
            let order = if structure[a] == Some(b) {
                BondOrder::Double
            } else {
                BondOrder::Single
            };
            set_order(&mut copy, a, b, order);
        }
        let written = copy.write_smiles_as_stored();
        canonical
            .insert(canonicalize_and_sort_smiles(&written, false).map_err(|e| format!("{e:?}"))?);
    }
    Ok((structures.len(), canonical))
}

fn main() {
    let stdin = io::stdin();
    let mut out = io::stdout().lock();
    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
        let smiles = line.split_whitespace().next().unwrap_or("");
        if smiles.is_empty() {
            continue;
        }
        match std::panic::catch_unwind(|| check(smiles)) {
            Ok(Ok((count, canonical))) => {
                let mut row = format!("{smiles}\t{count}\t{}", canonical.len());
                if canonical.len() > 1 {
                    for string in &canonical {
                        row.push('\t');
                        row.push_str(string);
                    }
                }
                let _ = writeln!(out, "{row}");
            }
            Ok(Err(error)) => {
                let _ = writeln!(out, "{smiles}\tERROR\t{error}");
            }
            Err(_) => {
                let _ = writeln!(out, "{smiles}\tPANIC");
            }
        }
    }
}
