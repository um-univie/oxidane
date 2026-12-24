//! Measures the definition "a bond is aromatic if it is aromatic in some Kekulé
//! structure" against perception from the deposited structure.
//!
//! Reads `CID<TAB>SMILES` lines. For each record, every Kekulé structure of the
//! atoms that need one π bond (up to `MAX_STRUCTURES`) is perceived with the
//! default model, which reads the given placement. Prints, tab-separated: CID,
//! number of structures, `capped` or `complete`, aromatic bonds as deposited,
//! in the union over structures, in the intersection, and the number of
//! distinct aromatic sets seen.
use oxidane::io::SmilesParseOptions;
use oxidane::molecule::aromaticity::{Aromatizer, default_aromaticity_model};
use oxidane::molecule::bond::BondOrder;
use oxidane::molecule::experimental::MoleculeExperimental;
use oxidane::molecule::pi_system::pi_demands;
use oxidane::prelude::*;
use std::collections::BTreeSet;
use std::io::{self, BufRead, Write};

/// Enumeration stops here; such records are reported as `capped`.
const MAX_STRUCTURES: usize = 256;

type BondKey = (usize, usize);

fn aromatic_bonds(molecule: &MolecularGraph) -> BTreeSet<BondKey> {
    let mut set = BTreeSet::new();
    for atom in 0..molecule.len() {
        for bond in &molecule.atom_bonds()[atom] {
            if bond.bond_order() == BondOrder::Aromatic && atom < bond.target() {
                set.insert((atom, bond.target()));
            }
        }
    }
    set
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

fn measure(smiles: &str, aromatizer: &mut Aromatizer) -> Option<String> {
    let options = SmilesParseOptions {
        aromaticity: None,
        ..SmilesParseOptions::default()
    };
    let mut molecule = MolecularGraph::from_smiles_single_with(smiles, options).ok()?;
    molecule.kekulize().ok()?;
    let model = default_aromaticity_model();
    let mut deposited = molecule.clone();
    let _ = aromatizer.aromatize(&mut deposited, model, None, false);
    let deposited_set = aromatic_bonds(&deposited);

    let n = molecule.len();
    let demand = pi_demands(&molecule);
    let mut double_inside = vec![0u8; n];
    let mut outside = vec![0u8; n];
    let mut edges = Vec::new();
    for atom in 0..n {
        for bond in &molecule.atom_bonds()[atom] {
            let (target, order) = (bond.target(), bond.bond_order());
            if demand[atom] == 1
                && demand[target] == 1
                && matches!(order, BondOrder::Single | BondOrder::Double)
            {
                if order == BondOrder::Double {
                    double_inside[atom] += 1;
                }
                if atom < target {
                    edges.push((atom, target));
                }
            } else if matches!(order, BondOrder::Double | BondOrder::Triple) {
                outside[atom] += 1;
            }
        }
    }
    let matched: Vec<bool> = (0..n)
        .map(|a| demand[a] == 1 && double_inside[a] == 1 && outside[a] == 0)
        .collect();
    edges.retain(|&(a, b)| matched[a] && matched[b]);
    let mut adjacency = vec![Vec::new(); n];
    for &(a, b) in &edges {
        adjacency[a].push(b);
        adjacency[b].push(a);
    }
    let atoms: Vec<usize> = (0..n).filter(|&a| matched[a]).collect();
    let mut structures = Vec::new();
    enumerate(&atoms, &adjacency, &mut vec![None; n], &mut structures);

    let mut union = BTreeSet::new();
    let mut intersection: Option<BTreeSet<BondKey>> = None;
    let mut distinct: BTreeSet<Vec<BondKey>> = BTreeSet::new();
    for structure in &structures {
        let mut copy = molecule.clone();
        for &(a, b) in &edges {
            let order = if structure[a] == Some(b) {
                BondOrder::Double
            } else {
                BondOrder::Single
            };
            for (from, to) in [(a, b), (b, a)] {
                for bond in copy.atom_bonds_mut()[from].iter_mut() {
                    if bond.target() == to {
                        bond.bond_order = order;
                    }
                }
            }
        }
        let _ = aromatizer.aromatize(&mut copy, model, None, false);
        let set = aromatic_bonds(&copy);
        union.extend(set.iter().copied());
        intersection = Some(match intersection {
            None => set.clone(),
            Some(previous) => previous.intersection(&set).copied().collect(),
        });
        distinct.insert(set.into_iter().collect());
    }
    let intersection = intersection.unwrap_or_default();
    Some(format!(
        "{}\t{}\t{}\t{}\t{}\t{}",
        structures.len(),
        if structures.len() >= MAX_STRUCTURES {
            "capped"
        } else {
            "complete"
        },
        deposited_set.len(),
        union.len(),
        intersection.len(),
        distinct.len().max(1)
    ))
}

fn main() {
    let mut aromatizer = Aromatizer::new();
    let mut out = io::stdout().lock();
    for line in io::stdin().lock().lines() {
        let Ok(line) = line else { break };
        let mut fields = line.split('\t');
        let (Some(cid), Some(smiles)) = (fields.next(), fields.next()) else {
            continue;
        };
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            measure(smiles, &mut aromatizer)
        }));
        let row = match result {
            Ok(Some(row)) => row,
            Ok(None) => "error".to_string(),
            Err(_) => "panic".to_string(),
        };
        let _ = writeln!(out, "{cid}\t{row}\t{smiles}");
    }
}
